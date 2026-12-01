# BlockParallelLM — Write the Seam Last

*English | [中文说明](#中文说明)*

Code, experiments, and LaTeX manuscript for **"Write the Seam Last: Which Dependencies Should a Block-Parallel Decoder Drop?"** (Qiran Li), alongside the broader three-stage research project on block-parallel language modeling.

---

## Core Idea

Block-parallel decoders accelerate generation by starting a new block before the previous block is finished. Because overlapping blocks cannot fully condition on each other, some token dependencies must be dropped.

When each block is written left to right (**Forward** staggering), the very first token of block $t$ is generated before the last token of block $t{-}1$ exists—dropping the strongest local dependency right at the **seam**.

Our rule is simple: **write the seam last**. By changing only the within-block generation order:

- **Reverse** ($\mathrm{R}_{s,1}$): writes each block from its last token to its first.
- **SkipFill** ($\mathrm{R}_{s,g}$, e.g. $L=16, s=8, g=8$): writes the right half of each block first, then fills in the left half one stagger later.

At the same stagger $s$, both keep the **exact same parallelism** and the **exact same number of dropped token pairs** as `Forward`, without delaying block starts, reading future blocks, or revising tokens—while moving every dropped dependency at least a block apart ($\ge 17$ tokens for `SkipFill` and $\ge 24$ for `Reverse` at $L=16, s=8$, vs. $1$ for `Forward`).

Using a two-stream Transformer where schedules differ **only in their attention mask**, an order-only control ($s = L$, same write order with no dropped context) decomposes each schedule's cross-entropy excess over `Causal` into:

$$\Delta = \text{Ordering cost} + \text{Information cost}.$$

## Key Results (RoPE Testbed, TinyStories, 7.2M Model)

Selected steady-state likelihood excess ($\Delta$ in nats/token over `Causal`, where `Causal` CE is 1.888 at 5k steps and 1.625 after 1 epoch) and free-generation sample NLL under an independent causal judge (`Judge`, `Seam`) and `Qwen3-0.6B-Base` (`Qwen`), from `paper/main-v2-rope.tex`:

| Decoder | Tokens/step | Closest dropped pair | 5k steps $\Delta$ (Order + Info) | 1 epoch $\Delta$ (Order + Info) | 1 epoch Judge / Seam / Qwen |
| --- | :---: | :---: | :---: | :---: | :---: |
| `Causal` (ref) | 1.00 | — | 0 | 0 | 2.43 / 2.38 / 3.11 |
| **SkipFill (ours)** | 1.75 | 17 | 0.279 (0.264 + **0.015**) | 0.277 (0.254 + **0.024**) | 3.05 / **2.73** / 3.61 |
| **Reverse (ours)** | 1.75 | 24 | 0.311 (0.299 + **0.012**) | 0.312 (0.295 + **0.017**) | 3.28 / 5.47 / 3.65 |
| `Forward` | 1.75 | 1 | 0.374 (0 + 0.374) | 0.382 (0 + 0.382) | 3.35 / 11.04 / 3.82 |
| `MTP-2` (self-spec.) | 1.50 | — | 0.068 | 0.075 | 2.59 / 2.60 / 3.25 |
| `BD3-LM` (conf., $T{=}8$) | 2.00 | — | — | — | 2.22 / 1.67 / 2.80<sup>*</sup> |
| **Reverse (ours)** | 7.00 | 16 | **0.470** (0.299 + 0.171) | **0.484** (0.295 + 0.189) | 3.47 / 5.57 / **3.79** |
| `Landing` (non-causal) | 7.00 | 2 | 0.545 | 0.571 | 3.43 / 5.33 / 3.84 |
| `Forward` | 7.00 | 1 | 0.617 (0 + 0.617) | 0.662 (0 + 0.662) | 3.69 / 11.56 / 4.02 |
| `MTP-7` (lossy) | 7.00 | 1 | 2.082 | 2.064 | 8.53 / 9.29 / 6.65 |
| `BD3-LM` (conf., $T{=}2$) | 8.00 | — | — | — | 6.32 / 3.36 / 5.25 |

<sup>*</sup>Confidence-ordered `BD3-LM` achieves lower judge NLL at low parallelism with lower unigram entropy (3.74 vs. 4.01 for `Causal`) and higher 4-gram repetition (2.30% vs. 0.79%).

**Main takeaways:**
1. **Information cost drops by >20× at 1.75 tok/step**, and `SkipFill` largely eliminates the seam failure in samples (`Seam` NLL 2.73 vs. 11.04 for `Forward` after 1 epoch). With 10× more data (219M tokens), the lead over `Forward` widens.
2. **Strongest at high parallelism (7.00 tok/step):** `Reverse` beats non-causal `Landing` read-ahead in likelihood and matches it in samples, while `BD3-LM` and lossy `MTP` degrade sharply at high parallelism.
3. **Low parallelism turns the trade-off:** lossless self-speculative `MTP-2` and confidence-ordered `BD3-LM` produce stronger sample NLL near 1.5–2.0 tok/step.
4. **Remaining fill-in junction:** tokens written last must join two fixed sides; this shrinks with training and is further analyzed (infill tests, LLM judge, branching, and junction RL) in `stage3/two_stream/`.

## Research Stages & Directory Layout

The repository is organized by research stage, with shared utilities at the top level and manuscripts in `paper/`:

| Path | Description |
| --- | --- |
| `common/` | Shared Transformer components (RMSNorm, SwiGLU, RoPE helpers), training utilities, and fixed-window dataset loader |
| `data_prep/` | Deterministic TinyStories download (with SHA-256 verification), deduplicated train/dev/test splits, byte-level BPE tokenizer, and dataset card |
| [`paper/`](paper/README.md) | LaTeX manuscripts (`main-v2-rope.tex`, `main-v2.tex`, `main.tex`), cached CSV/JSON metrics, TikZ/pgfplots figure scripts, and arXiv v1 upload bundle |
| [`stage1/`](stage1/README.md) | **Stage 1 (stopped):** block-latent system (backbone B, local decoder D, history encoder E, feedback student P). Docs remain here; code is preserved in git tag `stage1-latent-blocks` |
| [`stage2/`](stage2/README.md) | **Stage 2 (paper main experiments):** visibility schedules (`schedules.py`), `TwoStreamLM` / `PlanLM` (`models.py`), mask-only study (`mask/`), block-plan experiments (`plan/`), reimplemented `MTP` & `BD3-LM` baselines + `Qwen3-0.6B-Base` judge (`baselines/`), and tests (`tests/`) |
| [`stage3/`](stage3/README.md) | **Stage 3 (ongoing):** three-level hierarchical decoding (`three_level/`), continuous block latents (`latent/`), window decoder (`window/`), standalone CALM-style text VAE ([`vae/`](stage3/vae/README.md)), frozen-VAE energy pilots, and two-stream junction diagnostics / RLVR / RLAIF / value critic (`two_stream/`) |
| `colab/` | Resumable single-GPU experiment queue (`run_queue.py`, `queue_rope.py`, `queue_baselines.py`, `queue_all.py`) used to run all RoPE and baseline experiments |
| [`timestamps/`](timestamps/README.md) | Bitcoin-anchored OpenTimestamps proofs of idea/manuscript timestamps (**do not modify**) |
| `data/`, `runs/` | Prepared datasets and training outputs (gitignored, local only) |

## Quick Start & Reproduction

All commands are run from the repository root.

### 1. Environment

```bash
pip install -r requirements.txt
```

> Note: `stage2.baselines.lm_judge` (optional external `Qwen3-0.6B-Base` evaluation) additionally requires `transformers`.

### 2. Prepare TinyStories Data

```bash
# Download raw parquet shards with SHA-256 verification -> data/raw
python -m data_prep.download

# 100k stories (22.0M tokens) + 8192-vocab byte-level BPE -> data/prepared
python -m data_prep.prepare

# Optional: 1M stories (219M tokens) for one-epoch runs, reusing the same tokenizer -> data/prepared-1m
python -m data_prep.prepare --train-count 1000000 --tokenizer data/prepared/tokenizer.json --output data/prepared-1m
```

### 3. Train & Evaluate Schedules (Stage 2)

```bash
# Train mask-only two-stream models with RoPE (base 7.2M model, 5000 steps, seed 42)
python -m stage2.mask.train --pos-emb rope --schedule causal --out runs/rope-5k
python -m stage2.mask.train --pos-emb rope --schedule forward --stagger 8 --out runs/rope-5k
python -m stage2.mask.train --pos-emb rope --schedule reverse --stagger 8 --out runs/rope-5k
python -m stage2.mask.train --pos-emb rope --schedule reverse --stagger 8 --segment 8 --out runs/rope-5k  # SkipFill
python -m stage2.mask.train --pos-emb rope --schedule landing --out runs/rope-5k

# Order-only control (s = L = 16, no dropped dependencies)
python -m stage2.mask.train --pos-emb rope --schedule reverse --stagger 16 --segment 8 --out runs/rope-5k

# One-epoch run on 219M tokens
python -m stage2.mask.train --pos-emb rope --schedule reverse --stagger 8 --segment 8 \
  --data data/prepared-1m --epochs 1 --out runs/rope-1ep

# Summarize dev CE across runs
python -m stage2.mask.summarize runs/rope-5k

# Free-generation sampling and evaluation with an independently seeded causal judge
python -m stage2.mask.train --pos-emb rope --schedule causal --seed 43 --out runs/rope-5k
python -m stage2.mask.sample_eval --root runs/rope-5k \
  --runs causal-s42 forward8-s42 reverse8-s42 reverse8g8-s42 \
  --judge causal-s43 --out runs/rope-5k/sample-eval.json
```

### 4. Reimplemented Baselines (`MTP` & `BD3-LM`)

```bash
# Train MTP (K=2 or K=7) and BD3-LM on the exact same windows and budget
python -m stage2.baselines.train --model mtp --predict 2 --out runs/baselines-5k
python -m stage2.baselines.train --model mtp --predict 7 --out runs/baselines-5k
python -m stage2.baselines.train --model bd3 --out runs/baselines-5k

# Sample (MTP AR / self-speculative / lossy; BD3-LM random / confidence) and judge
python -m stage2.baselines.sample_eval --root runs/baselines-5k --runs mtp2-s42 mtp7-s42 bd3-s42 \
  --judge runs/rope-5k/causal-s43 --out runs/baselines-5k/sample-eval.json \
  --save-ids runs/baselines-5k/samples.pt

# Optional: score saved samples with Qwen3-0.6B-Base
python -m stage2.baselines.lm_judge --samples runs/baselines-5k/samples.pt \
  --tokenizer data/prepared/tokenizer.json --out runs/lm-judge/qwen3-0.6b.json
```

### 5. Full RoPE Experiment Queue & Tests

```bash
# Run the complete serial RoPE + baselines queue (used on a single NVIDIA L4 GPU)
python colab/run_queue.py --queue colab/queue_all.py \
  --work ./work --data ./data --mirror ./mirror --workers 1

# Run unit tests (distance bounds, visibility masks, two-stream shift invariance, baselines, stage 3)
python -m pytest
python -m pytest stage2/tests   # Paper proofs & Stage 2 checks only
```

## Manuscripts & Notes

- **Manuscripts (`paper/`):**
  - `paper/main-v2-rope.tex`: current v2 draft on the RoPE testbed with reimplemented `BD3-LM` and `MTP` baselines and `Qwen3-0.6B-Base` evaluation.
  - `paper/main-v2.tex`: v2 draft on the earlier learned-position testbed (includes full junction diagnostics and RL details).
  - `paper/main.tex` and `paper/arxiv-upload.zip`: v1 arXiv manuscript. See [paper/README.md](paper/README.md) for compilation instructions.
- **Stage 1 archive:** Stage 1 code was removed from the working tree during the 2026-11-04 reorganization and is preserved intact in git tag `stage1-latent-blocks` (`git checkout stage1-latent-blocks`).
- **Large binaries:** Checkpoints and prepared datasets (`*.pt`, `*.bin`, `*.npy`, `*.parquet`) are kept local only and excluded from git history.

---

## 中文说明

本仓库研究**块级并行语言模型（Block-Parallel LM）**的核心问题：**多个块交错并行生成时，不可避免要丢掉一部分词间依赖，丢哪些最划算？** 同时包含论文《Write the Seam Last: Which Dependencies Should a Block-Parallel Decoder Drop?》的全部代码、实验队列与 LaTeX 稿件。

### 核心想法与结论

- **接缝失效（Seam Failure）：** 块内从左往右写（`Forward` 错开）时，下一块的首词在上一块尾词生成之前就必须写出，丢掉的恰好是接缝处最强的相邻依赖；数据扩大 10 倍也无法缓解，因为缺的是上下文而非能力。
- **把接缝留到最后写：** 只改变块内写入顺序——**`Reverse`**（块内完全倒序）与 **`SkipFill`**（先写右半块，错开后回填左半块）——在并行度与丢弃依赖数量完全相同的前提下，把所有被丢掉的依赖挪到至少一个块之外。
- **代价分解：** 通过只改写序但不丢依赖的对照（$s = L$），将相对 `Causal` 的交叉熵增量拆分为**写序代价 + 信息代价**。
  - 在 **1.75 词/步** 下，改写序将信息代价压低 **20 倍以上**，`SkipFill` 基本消除样本接缝处的断裂（1 epoch 接缝评委 NLL 为 2.73，对比 `Forward` 的 11.04），且在 10 倍数据（2.19 亿 token）下优势进一步扩大。
  - 在 **7.00 词/步** 高并行度下，`Reverse` 在似然上优于非因果前瞻 `Landing`，样本质量与之持平，显著强于同规模复现的 `BD3-LM` 块扩散和有损 `MTP`。
  - 在 **1.5–2.0 词/步** 低并行度下，无损自推测 `MTP-2` 和按置信度揭开的 `BD3-LM`（伴随多样性下降、重复率上升）样本评委 NLL 更低。
  - **剩余瓶颈：** 最后回填词连接左右两侧的接合处（fill-in junction）仍会出现语义断裂；随训练量增大而收缩，在 `stage3/two_stream/` 中进一步做了填空测试、LLM 评委、分叉分析与接合处 RL。

### 研究阶段

| 阶段 | 时间 | 内容 | 状态 |
| --- | --- | --- | --- |
| [stage1](stage1/README.md) | 10-28 至 10-31 | 块级潜变量系统（主干 B、局部解码器 D、历史编码器 E、反馈学生 P） | 已停止，保留文档；代码在 tag `stage1-latent-blocks` |
| [stage2](stage2/README.md) | 10-31 起 | 倒序错开解码：RoPE 与绝对位置对照实验、块级计划、`MTP` 与 `BD3-LM` 复现基线、Qwen 评委 | 论文 v1/v2 均基于本阶段及 `stage3/two_stream/` |
| [stage3](stage3/README.md) | 11-01 起 | 三级解码（大 latent → 联合块 latent → 倒序错开解码）、独立 CALM 式文本 VAE（`vae/`）、冻结 VAE 试点，以及双流接合处诊断与 RL（`two_stream/`） | 进行中 |

### 目录一览

| 路径 | 内容 |
| --- | --- |
| `common/` | 各阶段共用模块：Transformer 组件（RMSNorm、SwiGLU）、训练工具、定长窗口数据读取 |
| `data_prep/` | TinyStories 下载（含 SHA-256 校验）、去重切分、8192 词表 BPE 与数据卡 |
| [`paper/`](paper/README.md) | 论文 LaTeX 稿件（`main-v2-rope.tex`、`main-v2.tex`、`main.tex`）、缓存数据、作图脚本与 arXiv v1 上传包 |
| [`stage1/`](stage1/README.md) | 阶段 1 文档（旧代码通过 `git checkout stage1-latent-blocks` 查看） |
| [`stage2/`](stage2/README.md) | 阶段 2 代码：`schedules.py`、`models.py`、`mask/`、`plan/`、`baselines/`（MTP / BD3-LM / Qwen 评委）、脚本、测试与文档 |
| [`stage3/`](stage3/README.md) | 阶段 3 代码：`latent/`、`window/`、`vae/`、`three_level/`、`two_stream/`、脚本、测试与文档 |
| `colab/` | 单卡可续跑实验队列（`run_queue.py`、`queue_rope.py`、`queue_baselines.py`、`queue_all.py`） |
| [`timestamps/`](timestamps/README.md) | 想法与稿件的 OpenTimestamps 比特币区块时间证明（**请勿改动**） |
| `runs/`、`data/` | 本地训练产物与数据集，不进 Git |

### 常用命令

所有命令均在仓库根目录运行（具体参数见上方英文 Quick Start 或各阶段子目录 README）：

```bash
# 1. 下载并准备数据（默认 10 万故事 / 2200 万 token）
python -m data_prep.download
python -m data_prep.prepare

# 2. 训练阶段 2 RoPE 模型（例如 SkipFill: s=8, g=8）
python -m stage2.mask.train --pos-emb rope --schedule reverse --stagger 8 --segment 8 --out runs/rope-5k

# 3. 汇总与测试
python -m stage2.mask.summarize runs/rope-5k
python -m pytest
```

### 仓库说明

- 远程仓库：`https://github.com/LAl4l4/block-latent-lm`（公开）。
- 阶段 1 代码在 2026-11-04 整理时从工作区移除，完整保留在 tag `stage1-latent-blocks`。
- 所有大文件（`*.pt`、`*.bin`、`*.npy`、`*.parquet`）仅保留在本地，不包含在 Git 历史中（旧文档中的 `1763f0f` 对应当前历史中的 `45a20d2`）。
- 2026-11-18 清理提交信息末尾的 `Co-Authored-By` 时改写了历史，时间证明对应的提交号映射见 [timestamps/README.md](timestamps/README.md)。
