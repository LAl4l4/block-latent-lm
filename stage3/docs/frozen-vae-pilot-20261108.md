# 冻结新 VAE 的 E/B/S 训练试点：2026-11-08

用户在独立 VAE 训练完成后要求检查当前功能并实际尝试训练。本轮新增匹配 512 维表示的入口，没有恢复旧的 64 维 energy 运行。

## 实际训练链

```text
过去已经完成的文字 → E → 按组因果 B → H
H + 四路独立噪声 → 联合 S → 四个 z → 冻结 VAE A → 本组 64 token
                                          ↓
                             实际生成的文字反馈到下一组
```

Q 只编码真实目标的各个 16-token 块，输出固定后验；Q/A 整体冻结，包含二者共享的词嵌入。E/B/S 使用独立参数，词嵌入复制 Q/A 的预训练初值，但不共享存储，之后允许更新。主干没有词 CE 或未来 latent 的 MSE 监督；E/B/S 只接受联合向量上 Energy score 的梯度。

第三阶段直接使用预训练 A，同时并行还原四份文字。这是检查新表示和采样器的基线，尚未训练或评估原方案中的倒序错开 D，也没有新增 H 辅助监督。

## 配置

| 项目 | 实际设置 |
| --- | --- |
| 固定 Q/A | `runs/vae-calm16-z512-20261108-s42/best.pt`，step 18500 |
| Q/A 权重内容 SHA256 | `d91cf2e80e6fee8040e35e09fac154fa12c67175862fbf6dc51373ce8195e108` |
| 数据 | `data/prepared-1m`，1,000,000 故事、219,461,066 train token、8192 词表 |
| 历史 / 目标 | 64-token prompt，4 个目标组；每组 4 份 × 16 token，总窗口 320 token |
| 表示 | 每份 z=512 维；联合向量 2048 维；H=4 个 512 维槽 |
| E / B / S | 2 / 2 / 4 层，宽 512，8 heads，FFN 1280 |
| 独立可训练参数 | E 10,260,992；B 6,036,480；S 12,590,080；合计 28,887,552 |
| 独立冻结参数 | Q/A 合计 21,246,976 |
| Energy | `mean(||prediction-target||₂) - 0.5*mean_offdiag(||prediction-prediction'||₂)` |
| 训练采样 | batch 32，每条件 N=8 个预测、M=100 个真实后验样本 |
| 优化 | AdamW，betas=(0.9,0.95)，weight decay=0.1，lr=0.0003，前 200 步预热，梯度裁剪 1 |
| 精度 / seed | 网络 CUDA BF16，后验采样与距离 FP32；seed 42 |
| 验证 | 每 250 步，固定 256 个 dev 窗口，每条件 N=32、M=100 |

四路噪声在 S 内相互注意，各次独立采样之间不相互注意。B 只读当前目标组之前已完成的组。训练中的真实未来仅供 Q 构造目标，不作为当前组 H 或 S 的输入。

后验抽样通过新适配器接入，明确使用 log variance。开跑前在 64 个 dev 窗口的 1024 个块上通过重建检查：后验采样 token=99.9390%、整块全对=99.0234%。这是小样本接入检查；独立 VAE test 成绩仍以 [VAE 报告](vae-calm16-20261108.md) 的 99.8938% / 98.4467% 为准。

## 指标和实际生成

先运行 1000 步并保存自由生成样本，再从完整优化器/RNG 检查点续至 3000 步；训练已结束，未留后台训练进程。最佳 dev 检查点为 step 3000，累计 24,576,000 个目标 token（含重复抽样），训练/验证累计计时约 370.54 秒，CUDA 峰值 allocated 显存约 2723 MiB。计时不含全部人工检查及最终样本评分。

| dev 步数 | 正确 H Energy ↓ | 打乱 H Energy ↓ | 条件优势 ↑ | H 跨样本标准差 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 30.35226 | 30.35079 | -0.00147 | 0.30285 |
| 500 | 27.01947 | 27.23277 | 0.21330 | 0.13875 |
| 1000 | 26.97331 | 27.24652 | 0.27321 | 0.24881 |
| 2000 | 26.89688 | 27.31789 | 0.42101 | 0.44884 |
| 3000 | 26.86598 | 27.35384 | 0.48785 | 0.50104 |

条件优势定义为同一窗口、同一噪声和目标下，打乱 H 的 Energy 减去正确 H 的 Energy。其置信区间按窗口计算，不能当作跨训练种子的稳定性证明。打乱是在每个验证 batch 内滚动 H；H 置零是另一种干预。

无条件对照包括标准正态，以及只从训练数据构造的 posterior bank。bank 包含 256 个 train 窗口对应的 1024 个完整组，每次保留该组四份后验的关联后抽样；不读 dev 的真实未来。它是文本片段检索式对照，不是条件生成模型。

1000 步时，模型虽已有显著条件优势，但自由生成仍是散词。64 个固定 dev prompt 上，本地 causal 评委的平均 CE：真实文字 1.9842、真实未来后验均值重建 1.9869、train bank 2.8127、标准正态 10.4641、模型 9.4173、打乱 H 9.4125。低重复率并不表示文字通顺。

step 3000 的条件优势近似 95% 区间为 **[0.45761, 0.51809]**。H 置零的 Energy 为 27.22450，标准正态为 27.34121，train bank 为 27.11547。相同检查点单独评估重现了训练结束时的全部 Energy 指标；Q/A 权重内容哈希保持不变，参数均无梯度。

最终选择 step 3000，在同样 64 个 prompt 上生成后续 256 token：

| 文字来源 | 评委 CE ↓ | 近似 95% 区间 |
| --- | ---: | --- |
| 真实后续 | 1.9842 | [1.9008, 2.0675] |
| 真实未来的后验均值 → A | 1.9869 | [1.9034, 2.0703] |
| 无条件 train bank 后验 → A | 2.8127 | [2.7404, 2.8850] |
| S，真实历史 H，评委也读真实过去 | 9.1964 | [9.1302, 9.2625] |
| S，实际生成文字逐组反馈 | 9.0307 | [8.9701, 9.0913] |
| S，逐组反馈并打乱 H | 9.0656 | [9.0071, 9.1241] |
| 标准正态 → A | 10.4641 | [10.4132, 10.5150] |

实际样本仍是散词和局部片语。例如首个 prompt 写到小蚂蚁 Andy，S 的续写开头为：

> thinks He also fun making such some apple and hisses mom Or wear them a feet brighter sound Today Tommy was was polite

相同 prompt 下，train bank 对照能还原通顺的其他故事片段，但没有按 Andy 的条件续写。该对照只证明已知后验样本可被 A 解出；它不能代替条件建模。S 的四元组重复率为 0 也不能掩盖语言结构失败。

使用真实过去时，生成依然很差，因此本轮失败不能仅归于实际反馈逐组累积误差。在这个训练预算下，S 学到的条件分布变化还不足以产出通顺文字。

## 采样分布检查与下一步判断

在 256 个 dev 窗口、每组 8 个样本上，对比真实未来后验抽样与使用真实历史的 S 输出，联合向量均为 2048 维：

| 量 | S 预测 | 真实未来后验 |
| --- | ---: | ---: |
| 联合向量范数的 RMS | 38.4563 | 38.3932 |
| 跨样本的维标准差均值 | 0.8420 | 0.8461 |
| 各维均值绝对值的均值 | 0.0414 | 0.0462 |
| A 的 token 最大类别概率均值 | 0.6407 | 0.9970 |

维均值 RMSE=0.04348，维标准差 RMSE=0.10143。这说明总体尺度已接近，而语言结构仍有很大差距；仅看范数、方差或 Energy 降低会给出过于乐观的印象。上述低阶统计不证明分布一致，decoder 置信度也不是准确率。

当前结论是：**接入和梯度链有效，H 有可测条件信息；新 VAE 的重建能力没有自动变成 S 的生成能力。** 有限的 3000 步尚未把 S 训练成可用的文本生成器，不能据此断言纯 Energy 的极限或整个三级架构不可行。

下一项有区分力的实验是固定少量历史/未来窗口做过拟合检查，要求 S 的样本经过冻结 A 后也能恢复该小集的文字结构，再决定增加通用训练量还是调整 S 的条件注入/分布表示。这个检查仍可以只训练 Energy，不需要把 token CE 或未来 MSE 接回 H。本轮没有执行这项额外实验。

## 使用方式与产物

在仓库根目录运行；新训练目录必须不存在：

```powershell
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.frozen_vae `
  --out runs/three-level-frozen-vae-new-s42 --steps 3000 `
  --batch-size 32 --draws 8 --targets 100 --lr 0.0003 --warmup 200
```

本轮 1000→3000 的恢复命令为：

```powershell
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.frozen_vae `
  --resume runs/three-level-frozen-vae-20261108/energy-s42/model.pt `
  --steps 3000 --eval-windows 256 --eval-every 250 --sample-prompts 64
```

单独评估与导出样本（会更新同目录的 `evaluation.json` 和 `samples.json`）：

```powershell
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.frozen_vae `
  --evaluate runs/three-level-frozen-vae-20261108/energy-s42/best.pt `
  --eval-windows 256 --sample-prompts 64
```

运行目录：[energy-s42](../../runs/three-level-frozen-vae-20261108/energy-s42/)。`model.pt` 含模型、优化器、数据采样及 CPU/CUDA/噪声/后验 RNG；`best.pt` 按最低 dev Energy 保存，适合评估。恢复会核对 codec 内容和数据/tokenizer 标识。中断请求或 `STOP` 文件在更新边界保存；`status.json` 的训练停止状态先于最终样本导出，判断整个进程结束应同时检查样本和进程状态。

- [实际配置](../../runs/three-level-frozen-vae-20261108/energy-s42/config.json)
- [训练/验证指标](../../runs/three-level-frozen-vae-20261108/energy-s42/metrics.jsonl)
- [1000 步样本](../../runs/three-level-frozen-vae-20261108/energy-s42/samples-step1000.json)
- [最终样本与评分](../../runs/three-level-frozen-vae-20261108/energy-s42/samples.json)
- [最终状态](../../runs/three-level-frozen-vae-20261108/energy-s42/final.json)
- [采样分布检查](../../runs/three-level-frozen-vae-20261108/energy-s42/latent-diagnostics.json)，[只读诊断脚本](../../runs/three-level-frozen-vae-20261108/energy-s42/latent_diagnostics.py)

## 验证与解释边界

15 项测试通过：新 VAE 适配器的块隔离、冻结参数和独立嵌入；Energy 到 B 的有效梯度；实际 rollout 对真实未来不敏感；真实历史诊断的当前组因果性；原 VAE 和 Energy probe 的相关检查。CUDA 训练、优化器/RNG 恢复与生成冒烟均已完成。

真实历史诊断逐组使用真实过去计算 H，并以真实过去作为评委前缀；实际 rollout 则反馈已解出的文字。`posterior_mean` 是读取真实未来的重建对照，不是可部署的生成方式。所有样本按固定长度的拼接流生成，包括 EOS，不在 EOS 处截断；未加温度过滤。评委为 `runs/schedule-mask/causal-s43`，CE 只作局部流畅性代理，不是本模型的 NLL，也不证明语义正确。

本轮只有一个种子、有限训练量，且相对旧 probe 同时改变了表示、宽度、数据与嵌入初始化，不能把差异单独归因于新 VAE。不同 latent 维度的 Energy 绝对值不可直接比较。本轮未测实际加速，也未验证倒序错开 D。
