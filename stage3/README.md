# 阶段 3：三级解码

2026-11-01 起，进行中。结构是：大 latent 指明 64 词的方向，联合采样出 4 个前后连续的块 latent z，每块 16 词再按倒序错开并行解码。用意是让 z 承担块级内容，看倒序错开能否在此基础上解决衔接处，并降低阶段 2 剩下的排序代价。

提出记录、结构和第 0 步结果见 [docs/idea-three-level.md](docs/idea-three-level.md)。

2026-11-07 的新增路线见 [冻结 VAE、联合 z 采样与 H 辅助监督](docs/three-level-frozen-vae-plan.md)：记录本轮架构调整、分阶段训练、后续消融与验收指标，并说明已暂停的冻结旧后验实验。该路线与下面的条件先验层级 VAE 分开记录。

## 进展

- 2026-11-08，按用户后续要求接入新 VAE，运行独立的 E/B/S Energy 训练试点（`three_level/frozen_vae.py`）。Q/A 完全冻结，四个 512 维 z 联合采样，再由 A 并行还原文字；配置、条件干预和实际生成结果见 [训练试点记录](docs/frozen-vae-pilot-20261108.md)。这轮没有训练倒序错开 D，旧 energy 运行继续保留。
- 2026-11-08，按用户要求新增独立 VAE 预训练（`vae/`）：CALM 式两阶段 FFN codec，16 token/块，对照 128/512 维 latent，单独评估后验采样和均值重建。训练入口见 [vae/README.md](vae/README.md)，配置与成绩见 [实验记录](docs/vae-calm16-20261108.md)。该次任务只训练独立 VAE，后续 E/B/S 试点见上一项。
- 第 0 步，连续块 latent（`latent/`）：结果已写入文档。
- 强 z + 小窗口解码器（`window/`）：扫描在 2026-11-03 跑完，完整结果在本地 `runs/schedule-window/`；与接合处有关的部分写在 [docs/three-level-step1-results.md](docs/three-level-step1-results.md) [第 7 节](docs/three-level-step1-results/01-vae-and-junction.md)。
- 第 1 步，完整三级解码（`three_level/`）：条件先验的层级 VAE，E → B → H，z ~ p(z | H)（4 份联合的低秩高斯），D 读 z、H 和左边一份的词按倒序错开写。capacity 4 时 bound 2.52、生成评委 CE 3.71；衔接处正常，但份内第 8 槽的接合处仍断（+2.9），robust 训练无效；固定加权的 RL 只是靠挪位置和套路绕开断点；改成压平逐槽曲线、只训练 D 并加对原模型的 KL 后，断点降了约三分之一，没有挪位置，也没有套话，换独立评委结论不变，但还没压平；瓶颈不在 KL，而在模型察觉不到自己写偏了；只弄乱左边的 robust 训练让前半段变乱；best-of-N 显示模型自己的分布里有能接上的补全；RLVR 压下了 slot 8，但成本挪到了判定窗口外的 slot 7；DAgger 让中间几个槽更多地看目标，但接合处只改善一点；去掉 z 换成阶段 2 的双流 transformer 后，断点表现完全一样，RLVR 让 slot 6–8 一起下降、曲线方差减半。改用 Haiku 当评委后发现：剩下的断点多是语义错误，主要原因是底座严重欠训练（只见过约 1850 万不同的 token）；同样的 256×6 在全量数据上完整跑一个 epoch 后，Haiku 分从 3.40 升到 4.52，断开比例从 64% 降到 40%，超过所有 RL；在它上面再做 RLVR，小评委看到凸起减半，但 Haiku 分不变；换成强得多的验证器也一样，说明逐词 NLL 奖励推不动语义，目前只有训练量和规模明显推动了 Haiku 分。第三方建议的两个小规模实验显示：尾部采样是最大的单一因素（top-p 0.9 就 +1.45，RL 的作用大约等于砍掉尾部）；填空本身的额外负担约 0.85 分；模型的 16 条补全里常有合格的，强评委的 NLL 就能把它挑出来，下一步值得做筛选后的蒸馏。过程和结果见 [docs/three-level-step1-results.md](docs/three-level-step1-results.md)，实现说明见 [docs/three-level-implementation.md](docs/three-level-implementation.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `schedules.py` | 在阶段 2 的调度上加块窗口（`window_visibility`）；三级解码按组错开的时刻与可见关系（`group_clock`、`group_visibility`） |
| `models.py` | LatentLM（每块 K 个连续潜变量槽，VAE）与 WindowLM（强 z + 小窗口解码器），复用阶段 2 的双流层 |
| `latent/` | `train`、`samples`、`one_block`（在真实上下文里重采样一块） |
| `window/` | `train`、`samples` |
| `vae/` | 独立文本 VAE：`model`、`train`；不读文字历史或 H，decoder 只读 z；包含采样/均值重建指标与可恢复检查点 |
| `three_level/` | 完整三级解码：`model`（E、B、先验、后验、D）、`train`、`samples`（逐组生成 + 评委）、`junction`（接合处实验）、`rl`（接合处的 RL 微调）、`dependence`（前半段对后半段的依赖）、`best_of_n`（从写偏的前缀出发能否接上）、`rlvr`（接上了就奖励）、`dagger`（best-of-N 当专家的 DAgger）；`frozen_vae` 是独立预训练 Q/A 上的新 E/B/S Energy 试点，支持恢复、条件干预与自由生成 |
| `two_stream/` | 去掉 z 的对照：阶段 2 双流 transformer 上的 A1 接合处实验、依赖测试和 RLVR（`rlvr`）、Haiku 评委试点（`llm_pilot`）、RLAIF（`rlaif`）、按可见范围分视图的填空/续写评估和 best-of-16（`fill_eval`）、本地 llama-server 评分（`local_grade`）、语义价值函数与分叉检验（`value`，配合 `rlvr train --value` 做逐词信用分配） |
| `scripts/` | 批量运行脚本（`.bat`） |
| `tests/` | 各模型与可见关系的测试 |
| `docs/` | 方向记录与结果 |

阶段 3 的代码会直接调用阶段 2 的调度、模型和采样评估，所以依赖 `stage2/`。

## 运行

在仓库根目录：

```powershell
& D:\Code\venv313\Scripts\python.exe -m stage3.latent.train --help
& D:\Code\venv313\Scripts\python.exe -m stage3.window.train --help
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.train --schedule reverse --stagger 8 --segment 8
```

结果写入 `runs/schedule-latent/`、`runs/schedule-window/`、`runs/three-level/`。
