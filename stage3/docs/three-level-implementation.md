# 三级解码：实现说明（第 1 步框架，2026-11-05 版）

代码在 `stage3/three_level/`（`model.py`、`train.py`、`samples.py`、`junction.py`）。调度在 `stage3/schedules.py` 的 `group_clock`、`group_visibility`。测试在 `stage3/tests/test_three_level.py`。批量脚本是 `stage3/scripts/run_three_level.bat`。设计来源见 [idea-three-level.md](idea-three-level.md)。本文只讲实现；实验过程和结果见 [three-level-step1-results.md](three-level-step1-results.md)。

## 0. 分工与版本变化

- **H 装主要信息**：主题、人物、情节走向，凡是能从前文预测的内容都放在 H 里。
- **z 补具体内容**：只装 H 预测不了的那部分。
- **D 只管表面**：局部语法和衔接。

**和上一版（2026-11-04）的区别**：上一版的 S 是"噪声输入的 Transformer，用 energy score 训练"，E、B 只能从 energy 拿梯度。结果 H 塌成了常数：H 在不同输入间的标准差低于 0.001，从 H 线性预测 z 的 R² 为 0，打乱 H 后 energy 不变。这一版改成**条件先验的层级 VAE**：

1. D 直接读 H，所以 H 从词 CE 拿到梯度；
2. KL 的先验从 N(0, I) 换成 p(z | H)，所以 KL 只罚 z 比 H 多带的信息；
3. 先验是 4 份联合的低秩高斯，一步采样，KL 可以闭式计算。

energy score 和单独训练的 S 都已删除。

## 1. 序列布局

```
prompt（1 组 = 64 词，完全已知） | 生成组 1（64 词） | 生成组 2（64 词）
                                  份0 份1 份2 份3      份0 份1 份2 份3      每份 16 词
```

默认参数是 `--prompt 64 --groups 2 --parts 4 --part-size 16`，序列长 192。prompt 必须是整数个组。

## 2. 子网络和它们的注意力

所有子网络都用阶段 2 的 `TwoStreamLayer`（pre-norm、RMSNorm、SwiGLU）。注意力范围完全由布尔 mask 决定，True 表示可读。

| 子网络 | 输入 | 注意力 | 输出 | 层数（默认） |
| --- | --- | --- | --- | --- |
| 历史编码器 E | 一组的 64 个词 + 4 个可学习槽 | 组内全双向 | 4 个槽的输出 = f_g | 2 |
| 主干 B | 各组的 f（组 × 4 个向量） | 按组因果：读同组和更早的组 | H_T = 前一组位置的 4 个输出 | 2 |
| 先验 p(z \| H) | H_T 的 4 个槽 + 每份一个查询 token | H 槽只读 H 槽；查询 token 读全部 H 槽和全部查询 token | 每份的 μ、log d、低秩因子 U 的行块 | 2 |
| 后验 q(z \| x, H) | 一份的 16 个真实词 + 本组 H 的 4 个槽 | 全双向 | 本份 z 的均值和对数方差（d_z = 64） | 2 |
| 解码器 D | 词、每份一个 z 位置、每组 4 个 H 位置 | 双流，见 2.3 | 每个生成词的 logits | 4 |

### 2.1 E 和 B：H 怎么来

- **E**：对 prompt 组和生成组 1..G−1 分别编码。每组 64 个词加 4 个槽，组内全双向，槽的输出就是 f_g。
- **B**：所有 f 加上组编号嵌入和槽编号嵌入后排成一条序列，按组因果，同组的槽互相可读。
- **H_T**：取 B 在前一组位置上的 4 个输出，所以 H_T 只依赖第 T 组之前的词（`test_history_is_group_causal`）。
- **训练信号**：H 同时被 D 的词 CE 和先验的 KL 训练，两条梯度都很直接。

### 2.2 先验 p(z | H)：一步联合采样

4 份的 z 拼成一个 D = 4·64 = 256 维的向量：

```
z_T = μ(H) + U(H)·ε_r + d(H) ⊙ ε,   ε_r ~ N(0, I_rank),  ε ~ N(0, I_256)
协方差 = U Uᵀ + diag(d²)
```

- **网络结构**：序列是 `[H_T 的 4 个槽 | 4 个份查询 token]`。每个份查询 token 输出本份 64 维的 μ、64 维的 log d，以及 U 的 64×rank 行块。
- **采样只需一次前向**，再做一次线性变换（`sample_prior`）。
- **4 份怎么相关**：靠 U。ε_r 在 4 份之间共享，所以 4 份的 z 相关。`--prior-rank 0` 时，给定 H 后各维独立；拿它和 rank > 0 比，就回答了设计文档里的问题 3：4 个 z 要不要联合采样（`test_prior_rank_controls_correlation_between_parts`）。
- **KL 是闭式的**：q 和 p 都写成 `LowRankMultivariateNormal`，KL 用 `torch.distributions.kl_divergence` 在 FP32 里计算。rank = 0 时，结果和对角高斯公式一致（`test_group_kl_matches_diagonal_formula_when_rank_zero`）。

### 2.3 D：倒序错开解码，窗口只在 mask 里

D 是双流结构，沿用阶段 2：

- **内容流**：192 个词位置、8 个 z 位置（2 组 × 4 份）、8 个 H 位置（2 组 × 4 个槽）。
- **查询流**：每个生成词一个查询，共 128 个。
- key 和 value 只来自内容流，查询流不被任何位置读。
- **前向次数**：整条序列只做一次前向，共用一份 KV cache。

mask（行读列），V 是词与词之间的可见矩阵（已含窗口）：

| 行 \ 列 | 词 | z 位置 | H 位置 |
| --- | --- | --- | --- |
| 生成词的内容行 | V + 自己 | 不读 | 本组的 4 个 H 槽 |
| prompt 词的内容行 | V + 自己 | 不读 | 不读 |
| z、H 的内容行 | 不读 | 只读自己 | 只读自己 |
| 生成词 i 的查询行 | V[i]（不含自己） | `--read-z own`：本份的 z；`group`：本组 4 份的 z | 本组的 4 个 H 槽 |

另外，每个查询向量还直接加上本份的 z。

**V 的规则**（`group_visibility`）：词 i 能读词 k，要同时满足三条：

1. k 写得比 i 早；
2. k 所在的份不在 i 的右边；
3. k 所在的份最多在 i 左边 window 份以内（默认 `--window 1`）。

prompt 按每 16 词一份计入，编号为 −4..−1。prompt 内部是普通因果。

**窗口只限制每一层直接读谁**：

- 左边一份的内容表示在下一层又读了它的左边，所以 4 层 D 最远能间接读到左边约 4 份（`test_decoder_window_is_per_layer`）。
- 同理，前一组的 H 也能经由前一组的词间接进来。它在本组开始前就已确定，所以是合法的。
- 后面各组的 H 和本组以外的 z 都读不到（`test_decoder_reads_only_visible_words_allowed_z_and_own_group_h`）。

**写词的时刻**（`group_clock`）：组内第 j 份晚 j·s 起步；一组写完，下一组才起步；组跨度 = 3s + 16。以 reverse, s=8, g=8 为例：

| | 份0 | 份1 | 份2 | 份3 |
| --- | --- | --- | --- | --- |
| slot 8..15（先写） | 0..7 | 8..15 | 16..23 | 24..31 |
| slot 0..7（后写） | 8..15 | 16..23 | 24..31 | 32..39 |
| 生成组 2 | 时刻 40..79 | | | |

- 每组 40 轮写 64 个词，即 1.6 词/步。
- 第 j 份的首词在时刻 8j+8 写，这时左边一份已经全部写完。
- 组间不重叠，所以第 2 组第 0 份的首词写的时候，第 1 组第 3 份已经全部写完。

## 3. 训练

每组的目标是合法的似然上界（不加 free bits 时就是 ELBO）：

```
−log p(x_T | 前文) ≤ E_q[ −log p(x_T | z_T, H_T, 窗口内的词) ] + KL( q(z_T | x_T, H_T) ‖ p(z_T | H_T) )
```

一个训练循环，端到端，**不做 detach**：

- 损失 = 词 CE + β · max(批平均 KL, 4·capacity) / 64；
- β 在前 1000 步从 0 线性升到 1；
- capacity（`--capacity`，默认 16 nats/份）是 free bits：KL 低于它的部分不罚，保证 z 不会被完全忽略。
- `--robust`（默认关闭）：D 读弄乱的输入（z 加噪、整份替换、10% 随机词），目标仍是真实文本；E 和后验仍读真实文本。在 capacity 4 下它让结果变差，见结果文档第 6 节。

梯度流向（`test_losses_train_every_part_through_ce_and_kl` 检查了每一路）：

| 损失 | 更新的参数 |
| --- | --- |
| 词 CE | D；E、B（经 D 读 H）；后验（经 z）；共享词嵌入 |
| KL | 先验网络；E、B（经先验读 H）；后验 |

## 4. 生成（`samples.py`）

对每个生成组 T：

1. 用已写好的词算 H。第 T 项只依赖之前的组；后面各组的 H 此时还是错的，但本组不读它们。
2. 从 p(z | H_T) 一步采出本组 4 个 z。`--z posterior` 时，改用真实文本的后验均值，相当于完美先验，用来单独检验 D。
3. D 按 `rounds(V)` 的轮次写本组 64 个词，同一轮内互不可见的词同时采。每轮重算一次前向，没有 KV cache。

**评委打分**：评委是阶段 2 的 causal-s43（prompt 16 + 7×16 = 128 词）。对每个生成组，取以它结尾的 128 词窗口，评委的最后 4 块正好是这一组的 4 份。报告以下指标：

- 总评委 CE；
- 按 [份, 槽] 的评委 CE；
- 组首衔接（份0 slot 0）；
- 组内衔接（份1..3 slot 0）。

`junction.py` 做接合处实验：其余位置保留真实文本，只重写某一份的前半段，或先写后半段再写前半段，看第 8 槽比真实文本高出多少；还有一行是让评委自己写前半段，作为看不到后半段时的基线。

## 5. 验证指标（`train.py` 的 dev 记录）

| 指标 | 含义 |
| --- | --- |
| `bound` | 词 CE + KL / 64：真实 KL、不加 free bits 的似然上界，nat/词，可以和 causal LM 直接比 |
| `word_ce` | 后验 z 下的词 CE |
| `kl_per_part` | KL(q ‖ p(z \| H)) / 4：z 比 H 多带的信息；停在 capacity 上说明 free bits 在起作用 |
| `word_ce_prior_z` | 同样的真实词，但 z 从 p(z \| H) 采样。z 描述的是另一种可能的续写，所以这个数一定偏高，只能看趋势 |
| `h_std` | H 在不同样本之间的标准差；接近 0 说明 H 又塌了 |
| `ce_by_part_slot` | [份, 槽] 的词 CE（两组平均） |

## 6. 结果

见 [three-level-step1-results.md](three-level-step1-results.md)。目前最好的设置是 capacity 4：bound 2.52，生成评委 CE 3.71（5000 步，单种子）。RTX 4060 上每步约 0.19 秒，5000 步约 16 分钟。

## 7. 需要注意的选择

1. **capacity**：free bits 强制 z 至少装 capacity nats/份，默认是 16。实测 capacity 4 比 16 好，而且两次 KL 都停在下限上，说明模型还想让 z 装得更少；下一步可以试 1 或 0（纯 ELBO），看 z 会不会塌、H 会不会接走更多。
2. **先验是高斯**：给定 H 时 z 只能是（低秩）高斯。H 承担主要信息、z 只装残差细节时，通常够用；不够时可以在 μ(H) 上加 flow。
3. **D 的词内容流不读 z**，z 只经由查询进入；但生成词的内容流读本组 H。
4. **后验读 H**：q(z | x, H) 让 z 更容易只编码残差。
5. **组间不重叠**：下一组要等 H_{T+1}，所以必须等上一组写完。

## 8. 运行

```powershell
# 当前最好的设置（结果在 runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42/）
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.train --schedule reverse --stagger 8 --segment 8 --capacity 4

# 接合处实验
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.junction --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42

# 4 组对照 + 生成打分，约 1.2 小时（脚本里 capacity 仍是默认的 16）
stage3\scripts\run_three_level.bat
```

| 运行 | 对比的是 |
| --- | --- |
| reverse8g8 r8 | 主方案 |
| reverse8g8 r0 | 问题 3：4 个 z 要不要联合 |
| forward8 r8 | 问题 1：给定 z 和 H，倒序在衔接处还有没有用 |
| causal r8 | 上界 |
