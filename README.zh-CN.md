# Write the Seam Last：块级并行解码器该丢掉哪些依赖？

*[English](README.md) | 中文*

本仓库是 Qiran Li 的论文《Write the Seam Last: Which Dependencies Should a Block-Parallel Decoder Drop?》的代码、实验和 LaTeX 源文件，也包括这篇论文所在的整个块级并行语言模型研究。论文已作为预印本发布在 Zenodo，[doi:10.5281/zenodo.24706461](https://doi.org/10.5281/zenodo.24706461)，源文件是 [`paper/main-v2-rope.tex`](paper/main-v2-rope.tex)。

## 结论

块级并行解码器在上一块还没写完时就开始写下一块，所以必须丢掉一部分词之间的依赖。如果每块都从左往右写，丢掉的恰好是衔接处（seam）：下一块的首词写出来的时候，上一块的尾词还不存在，样本就在这里断开。

我们的做法是把衔接处留到最后写。有两种块内顺序可以做到：**Reverse** 把每块从最后一个词倒着写到第一个词；**SkipFill** 先写每块的右半，错开一步后再回填左半。两者的并行度和丢掉的依赖数都和从左往右的错开方案相同，但每个被丢掉的依赖都至少隔开一个块。

实验里各模型只有 attention mask 不同；一个只改写序、不丢依赖的对照，把"学会新写序的代价"和"丢掉上下文的代价"分开。在每步 1.75 词时，改写序把后一项代价降低了一个数量级以上，在测试的两种速度下都是最好的因果调度，并且基本消除了样本里的衔接处断裂。在每步 7 词时，Reverse 的似然优于非因果的前瞻方案，样本与之持平；同规模训练的块扩散（BD3-LM）要降到每步约 4 词才接近它的样本，有损的多词预测（MTP）在任何速度下都差得很远。并行度低时结论反过来：自推测的 MTP 样本更好，按置信度揭开的块扩散也更好，但多样性明显下降。

剩下的问题是回填处的接合（fill-in junction）：最后写的词要同时接上两侧已经固定的内容。这个问题随训练量增加而缩小；在较早的绝对位置编码测试平台上，用接合处奖励做强化学习进一步缓解了它，代价是真实文本上的交叉熵变高。

论文的表格列出了所有解码方式在两种训练量下的结果，由 [`paper/scripts/make_figures_v2_rope.py`](paper/scripts/make_figures_v2_rope.py) 从 [`paper/data/v2rope.json`](paper/data/v2rope.json) 生成。

## 局限

- 所有实验都只用一个小模型：7.2M 参数，在 TinyStories 上训练；另有一个在绝对位置编码平台上的 31.5M 单 seed 容量检查。5000 步用了三个 seed，一个 epoch 用了一到两个。
- 并行度按串行解码步数计算，不是实际耗时。倒序写法还会让第一个可读的词晚出现一个块。
- BD3-LM 和 MTP 是我们自己复现的，模型大小、数据和训练步数与我们的模型一致，但训练目标和计算量不同；BD3-LM 的似然是一个界。
- 样本质量由模型打分：一个用另一个 seed 训练的同平台因果模型，以及 Qwen3-0.6B-Base。两个评委都偏好较窄的分布。
- LLM 评委、分叉分析和强化学习的结果来自绝对位置编码平台；在那里，LLM 评委和一位人工评审只有中等程度的一致，强化学习只跑了一个 seed。

## 目录

- [`paper/`](paper/README.md)：论文稿件。`main-v2-rope.tex` 是当前版本，`main-v2.tex` 是较早的绝对位置编码版本，`main.tex` 是第一版，已不再修改。目录里的 README 说明了每个数字的来源和编译方法。
- [`stage2/`](stage2/README.md)：论文的实验。`schedules.py` 定义各调度的可见关系，`models.py` 是双流模型，`mask/` 负责训练和样本评估，`baselines/` 是复现的 MTP、BD3-LM 和 Qwen 评委，`tests/` 是距离下界的穷举检验。
- [`stage3/`](stage3/README.md)：进行中的工作。其中 `two_stream/` 是论文里回填接合处的实验（填空测试、LLM 评委、分叉分析、强化学习）；其余部分研究带块 latent 的分层解码，以及[独立的文本 VAE](stage3/vae/README.md)。
- [`stage1/`](stage1/README.md)：已停止的第一阶段（块级潜变量系统）。这里只留了文档，代码在 git tag `stage1-latent-blocks`。
- `common/` 是共用的模型和训练代码，[`data_prep/`](data_prep/DATASET_CARD.md) 负责下载和准备 TinyStories，`colab/` 是跑完所有旋转位置编码实验的可续跑队列。
- [`timestamps/`](timestamps/README.md)：想法和稿件写成时间的 OpenTimestamps 证明，请勿改动。
- `data/` 和 `runs/` 只在本地，不进 git。

## 运行实验

代码在 Python 3.13 和 `requirements.txt` 固定的包版本下运行；Qwen 评委还需要 `transformers`。所有命令都在仓库根目录执行。

```sh
pip install -r requirements.txt

# TinyStories：10 万条训练故事和 8192 词表的 BPE tokenizer -> data/prepared
python -m data_prep.download
python -m data_prep.prepare

# 一个 epoch 实验用的 2.19 亿 token 数据，沿用同一个 tokenizer
python -m data_prep.prepare --train-count 1000000 --tokenizer data/prepared/tokenizer.json --output data/prepared-1m

# 训练一个调度，SkipFill：基础模型，5000 步，seed 42 -> runs/rope-5k/reverse8g8-s42
python -m stage2.mask.train --pos-emb rope --schedule reverse --stagger 8 --segment 8 --out runs/rope-5k

# 距离下界和可见关系的穷举测试
python -m pytest stage2/tests
```

其他调度只需换参数：

| 调度 | 参数 |
| --- | --- |
| Causal | `--schedule causal` |
| Forward | `--schedule forward --stagger 8` |
| Reverse | `--schedule reverse --stagger 8` |
| SkipFill | `--schedule reverse --stagger 8 --segment 8` |
| Landing（非因果前瞻） | `--schedule landing` |

错开 8 对应每步 1.75 词，错开 0 对应每步 7 词；只改写序的对照用错开 16。基线用 `python -m stage2.baselines.train --model mtp --predict 2`（或 `--predict 7`）和 `--model bd3` 训练。论文附录 B 列出了每个结果对应的命令。

所有旋转位置编码实验都作为一个串行队列在单张 NVIDIA L4 上跑完，5000 步的训练约 5.5 分钟，一个 epoch 约 30 分钟：

```sh
python colab/run_queue.py --queue colab/queue_all.py --work ./work --data ./data --mirror ./mirror --workers 1
```

## 这项工作是怎么做的

研究问题、核心想法（每块的首词放在上一块的尾词之后写）以及对照实验的设计都来自作者本人；之后的研究路线也是：用样本而不只是交叉熵来评判调度，从样本中诊断出衔接处断裂和回填接合处的问题，并提出用强化学习解决接合处。作者主导了整个工作，并核对了所有报告的结果。

在作者的指导下，AI 助手（Claude）把想法落实为具体的调度，推导了距离下界的证明，按作者的要求提出并复现了外部基线，编写代码、运行实验，并起草了大部分文字。一个 OpenAI 助手帮助重新组织过较早版本的稿件。距离下界另有穷举测试验证。另外，实验中用语言模型给样本打分：Qwen3-0.6B-Base，以及在绝对位置编码平台上的 Claude Haiku 5.5；这属于实验本身，不属于写作。

## 版本与引用

- `paper/main.tex`：第一版，绝对位置编码，已不再修改；`paper/arxiv-upload.zip` 是它的 arXiv 上传包。
- `paper/main-v2.tex`：第二版，绝对位置编码，包含完整的接合处诊断和强化学习。
- `paper/main-v2-rope.tex`：当前版本，旋转位置编码，加入了外部基线；Zenodo 上发布的就是这一版。

git 历史改写过两次：2026-10-31 删除大文件，以及 2026-11-18。因此旧文档里引用的提交号与现在不同，对应关系见 [`timestamps/README.md`](timestamps/README.md)。

```bibtex
@misc{li2026seam,
  author    = {Qiran Li},
  title     = {Write the Seam Last: Which Dependencies Should a Block-Parallel Decoder Drop?},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24706461},
  url       = {https://doi.org/10.5281/zenodo.24706461}
}
```
