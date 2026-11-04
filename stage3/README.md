# 阶段 3：三级解码

2026-11-01 起，进行中。结构是：大 latent 指明 64 词的方向，联合采样出 4 个前后连续的块 latent z，每块 16 词再按倒序错开并行解码。用意是让 z 承担块级内容，看倒序错开能否在此基础上解决衔接处，并降低阶段 2 剩下的排序代价。

提出记录、结构和第 0 步结果见 [docs/idea-three-level.md](docs/idea-three-level.md)。

## 进展

- 第 0 步，连续块 latent（`latent/`）：结果已写入文档。
- 强 z + 小窗口解码器（`window/`）：扫描在 2026-11-03 跑完，完整结果在本地 `runs/schedule-window/`；与接合处有关的部分写在 [docs/three-level-step1-results.md](docs/three-level-step1-results.md) 第 7 节。
- 第 1 步，完整三级解码（`three_level/`）：条件先验的层级 VAE，E → B → H，z ~ p(z | H)（4 份联合的低秩高斯），D 读 z、H 和左边一份的词按倒序错开写。capacity 4 时 bound 2.52、生成评委 CE 3.71；衔接处正常，但份内第 8 槽的接合处仍断（+2.9），robust 训练无效；RL 能把断点压下去，但目前是靠挪位置和套路绕开，还没学会接上，下一步是压平逐槽曲线的 RL。过程和结果见 [docs/three-level-step1-results.md](docs/three-level-step1-results.md)，实现说明见 [docs/three-level-implementation.md](docs/three-level-implementation.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `schedules.py` | 在阶段 2 的调度上加块窗口（`window_visibility`）；三级解码按组错开的时刻与可见关系（`group_clock`、`group_visibility`） |
| `models.py` | LatentLM（每块 K 个连续潜变量槽，VAE）与 WindowLM（强 z + 小窗口解码器），复用阶段 2 的双流层 |
| `latent/` | `train`、`samples`、`one_block`（在真实上下文里重采样一块） |
| `window/` | `train`、`samples` |
| `three_level/` | 完整三级解码：`model`（E、B、先验、后验、D）、`train`、`samples`（逐组生成 + 评委）、`junction`（接合处实验）、`rl`（接合处的 RL 微调） |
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
