# 让主干少跑：同算力下比 AR 更快、更好——研究现状（2026-11-14）

## 提出记录

- **提出人：** 本项目作者（用户本人），2026-11-14。
- **原话：** "我的核心是，让主干少运行，把一些东西外包出去，以此在同样计算量下获得比ar更快的速度和更好的质量，这个着力点，并非必须是latent+reverse架构"
- **本文：** Claude 按用户要求做的文献调研。多数细节只核对到摘要、项目页或正文前半部分，引用具体数字前要回原文确认。

## 先把"省"拆成两种

| | 省 FLOPs | 省串行步数 |
| --- | --- | --- |
| 含义 | 每个 token 平均花的主干算力更少 | 每次主干调用产出多个 token |
| 带来的好处 | 同算力下可以换更大的主干，**质量**可能更好 | **延迟**更低，更快 |
| 不保证的东西 | 不一定更快（局部解码可能仍逐词串行） | 不一定省算力（扩散 LM 每 token 的 FLOPs 反而更多） |

"同算力下更快且更好"需要两者兼得：省下的 FLOPs 换质量，省下的步数换速度。下面六条路线，大多只拿到其中一种。

## 路线一：大小网络分层，主干只在块上跑（global–local）

主干每块（patch/chunk）只跑一次，块内由小网络处理。

- **MegaByte**（Meta，NeurIPS 2023）：字节级，大模型处理 patch，小模型在 patch 内逐字节生成。
- **[Block Transformer](https://arxiv.org/abs/2406.02657)**（KAIST/Google，NeurIPS 2024）：底层把 token 聚成固定块，块级做全局注意力；上层的局部解码器只看块内。到 1.4B，同等 perplexity 下吞吐提高 10–20 倍（代价是参数更多）。
- **[BLT](https://arxiv.org/abs/2412.09871)**（Meta，2024-12）：按下一字节的熵动态切 patch；做了到 8B 的 FLOP 受控 scaling 研究。固定推理成本时，同时增大 patch 和模型，scaling 优于按 token 的模型。
- **[H-Net](https://arxiv.org/abs/2507.07955)**（Hwang、Wang、Gu，ICLR 2026）：端到端学习分块边界。算力和数据都匹配时，单级字节 H-Net 好于 BPE Transformer；两级 H-Net 追平两倍大小的 Transformer。
- **[Cartesia 受控对比](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)**（2026-10）：10¹⁸–10²⁰ FLOPs 的 scaling 梯度上，H-Net 在每个预算都最好；BLT 式熵分块要 1.40 倍算力才追平验证损失，BPE 在 OLMES 上要 2.06 倍。结论：边界必须端到端学。
- 后续：[ATDC](https://arxiv.org/abs/2605.30080)（2026-05）在 H-Net 上小幅改进。
- **[SuperBPE](https://arxiv.org/abs/2503.13423)**（2025）：同一思路在分词层面实现。允许跨词 token，同样文本少用约 33% 的 token；8B、算力固定时 30 项任务平均 +4.0%，推理算力少 27%。

**判断：** "同算力质量更好"的证据，这条线最强。本质是让主干处理更大的单位，把省下的 FLOPs 换成更大的主干。但块内仍是逐 token（或逐字节）串行解码，速度收益来自小网络便宜，不来自并行。

**和我们的关系：** stage 1 的块级 latent 系统就属于这一类，只是加了延迟反馈。接缝问题正是在"想让局部解码跨块并行"时才出现的。

## 路线二：一次主干调用出多个 token（MTP、并行解码）

- **MTP**（[Gloeckle et al.](https://arxiv.org/abs/2404.19737)，ICML 2024）：共享主干、多个输出头，比较时算力匹配。13B 规模多解出约 15% 的代码题，自投机解码约快 3 倍。
- **MTP 后续（2026）：**
  - [MTP Done Right](https://arxiv.org/abs/2610.38331)：Soft-MTP，167M–1.2B 每个规模都改善 NTP perplexity 和投机速度。
  - [AdaMTP](https://arxiv.org/abs/2608.00434)：自适应预测跨度。
  - [训练后 MTP 头](https://arxiv.org/abs/2610.00888)：用少 10³–10⁴ 倍的算力追平联合预训练的头。
- **[PLM：Parallel Language Models via Variational Decoding](https://arxiv.org/abs/2610.26693)**（Draxler、Mandt 等，2026-10），**目前最直接的对手：**
  - 每个位置配一个离散辅助变量（512 个固定单位向量，按模型概率做加权 Voronoi 划分），并行 token 之间的依赖全部由辅助变量承载。
  - 给定辅助变量后，解码器一次并行给出 16 个 token，编码器再做验收。
  - ELBO 正好拆成"AR 损失 + 并行解码损失"，编码器和解码器共享权重。
  - 规模 80M–1.3B，外推到 3B。
  - 1.3B 后训练后，和同样训练的 AR 相比：GSM8K 32.6 对 27.9（快 5.7 倍），MATH-500 和 HumanEval 也更好，IFEval 略低。
  - 严格验收下每次调用只接受约 2 个 token；放宽验收多接受约 46%，质量稍降。
  - 局限：离上下文越远，提议质量越差；质量评判依赖 LLM（Phi-4）；代码尚未发布。
- **[LCLM](https://arxiv.org/abs/2609.07129) / [LatLM](https://arxiv.org/abs/2610.23951)**（Ver Steeg 组）：行交错并行。LCLM 881M，每次前向 2.94 个 token，CE 2.44（AR 为 2.39），代价集中在行首词。详见 [倒序错开想法记录](../../stage2/docs/idea-reverse-staggered.md)。
- **其他：**
  - [SuperThoughts](https://arxiv.org/abs/2606.13862)：两个 token 一步，"同算力更好"只是动机假设，没有证明。
  - [HiLP](https://arxiv.org/abs/2608.05806)：预测更高层的 latent，减轻 latent 多步推演的误差积累，并提升投机效率。

**判断：** "更快且不差于 AR"已经有人在 1.3B 上拿到了（PLM）。这个主张不再是空白。

## 路线三：连续块向量与 latent 先验

- **[CALM](https://arxiv.org/abs/2510.27688)**：每 4 个 token 压成一个向量（重建率 99.9%），energy 头一步采样；声称性能–算力权衡明显优于离散基线。2026 年只看到外围跟进（Projected Autoregression、Physical Transformer），没有 scaling 后续。
- **[Patch-level training](https://arxiv.org/abs/2407.12665)**（Shao 等，ICLR 2025 spotlight）：先在 token 均值组成的 patch 上训练，再切回 token 级；训练成本降到 0.5 倍且不掉点。只省训练，推理不变。
- **latent 扩散一支：** [BLD](https://arxiv.org/abs/2610.09311)（每 16 token 一个 512 维 latent，8 个一组用 flow 联合去噪，各块独立并行解码）、[PSF](https://arxiv.org/abs/2610.12898)、[AURORA-LM](https://arxiv.org/abs/2608.02602)、[Cola DLM](https://arxiv.org/abs/2605.06548)、[Cola2](https://arxiv.org/abs/2610.31305)。速度优势明显，质量与 AR 持平或略低。BLD 在 594M 时生成困惑度 26.6（同表 AR 为 26.5），吞吐约为 AR 的 6 倍。

## 路线四：扩散 LM，整块并行去噪

- **[DiffusionGemma](https://arxiv.org/abs/2608.00146)**（Google DeepMind，2026-07）：
  - 从 Gemma 4 26B-A4B 热启动，256 token 一块，每块约 12 次前向（每次前向约 20 个 token），总前向次数不到 AR 的 5%。
  - H100、batch 1 时实测快 7.1 倍。
  - 但每 token 的 FLOPs 比 AR 多，难推理任务掉点（AIME 69.1 对 84.2）；并发约 32 个请求时，AR 反而吞吐更高。
- **数据受限时扩散更好**（[Ni et al. 2511.03276](https://arxiv.org/abs/2511.03276)；Prabhudesai et al. 2025）：唯一数据稀缺、可以多轮训练时，扩散 LM 超过 AR。但它更费算力，优势只在"数据而非算力是瓶颈"时成立。
- 测速提醒：[2610.25835](https://arxiv.org/abs/2610.25835) 发现每次前向产出的 token 数随任务和语言变化很大。

**判断：** 快（尤其小 batch），但与"同算力"的要求正好相反：每 token 算力更多，算力受限时质量不如 AR。

## 路线五：不改模型的推理加速（投机解码）

- EAGLE-3 仍是 2026 年的事实标准。后续工作：
  - [HCSpec](https://aclanthology.org/2026.acl-long.353.pdf)（ACL 2026）：比原始解码快 2.45–3.72 倍。
  - [LK Losses](https://arxiv.org/abs/2602.23881)（ICML 2026）：直接优化接受率。
  - [SpecForge](https://arxiv.org/abs/2603.18567)：最高快 4.48 倍。
- 无损：质量与 AR 完全相同，不会更好；大 batch 时收益缩小。

**判断：** 这是任何"更快"主张都必须比的基线。方法若不比"AR + EAGLE-3"更快，审稿人会说直接用投机解码就好。

## 路线六：按 token 分配算力（MoD、跳层、早退）

- Mixture-of-Depths（DeepMind，2024）：部分 token 跳过某些层。
- [GateSkip](https://arxiv.org/abs/2510.13876)：二手页面称是 ICLR 2026；在指令微调模型上约省 50% 算力而质量接近，并指出 router 式 MoD 训练不稳定。
- 只省 FLOPs，不省串行步数；不规则计算难以 batch，实测加速有限。

## 总体判断

1. **"同算力质量更好"：** 证据最强的是分层与动态分块（H-Net > BLT > BPE；SuperBPE）。共同点是主干处理更大的单位，但仍逐 token 串行。
2. **"更快且不差于 AR"：** PLM（1.3B）、MTP 加自投机、投机解码已经拿到；扩散 LM 更快，但每 token 算力更多。
3. **两者兼得：** 目前没有一篇在匹配算力下同时给出"质量明显好于 AR"和"实测显著更快"的完整证据。H-Net/BLT 不并行，PLM 和 BLD 的质量是持平或部分任务更好，DiffusionGemma 质量下降。这是空白，也是竞争最激烈的地方：Meta、Google DeepMind、ByteDance、Cartesia（Gu）、UCI（Mandt）、Ver Steeg 组都在做。

## 对本项目可能的切入点（待用户决定）

- **A. 分层主干 + 跨块并行局部解码 + 倒序错开。** H-Net/Block Transformer 已证明"主干在块上跑"能省 FLOPs、换质量，但它们的局部解码是串行的。让各块的局部解码并行起来，就会出现接缝（LCLM/LatLM/PSF 已证实），倒序错开是因果的解法。这把 stage 2 的结果放到了"同算力质量"证据最强的那条线上，也正好对应"省 FLOPs + 省步数"的两半。
- **B. 和 PLM 正面比较。** PLM 的块从前缀连续往后写，没有块间接缝，但离上下文越远提议越差，需要验收。倒序错开把难的位置排到最后写，可能接受更多 token；这是可以检验的假设，不是已知结果。
- **必比基线：** 同算力 AR、AR + EAGLE-3（或 MTP 自投机）、Block Transformer 或 H-Net、PLM；报告实测 latency/throughput（batch 1 和大 batch 都要），以及匹配训练 FLOPs 的质量。
