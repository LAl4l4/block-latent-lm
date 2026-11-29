# 独立文本 VAE

目的：先建立固定、可可靠重建的块表示，再给三级模型的联合采样器提供监督。本目录只训练 Q/A，不启动 E/B/S 或调度解码器 D 的训练。

本轮实际配置、容量对照和成绩见 [2026-11-08 实验记录](../docs/vae-calm16-20261108.md)。

采用 CALM 式两阶段 FFN：每个词先走残差 FFN，拼接整块后压缩，再经 FFN 输出后验均值和 log variance；A 从一个 z 展开整块并行预测。A 只接收 z，不读取真实 token、邻块或 H。输入/输出词嵌入共享权重。

与 CALM 一致的核心目标：

```text
z = mu + exp(logvar / 2) * epsilon
loss = token_mean_CE + beta * mean_batch(sum_dims(max(KL_dim, floor))) / block_size
KL_dim = (mu**2 + exp(logvar) - 1 - logvar) / 2
```

默认 beta=0.001、逐样本逐维 KL floor=0.5、token dropout=0.15、latent dropout=0.15。两种 dropout 只在训练时开启。floor 不是实际 KL 必须达到的下界，不保证所有维度都携带信息。训练包含被遮词的重建，不要求带遮词的训练准确率接近 100%。

本项目适配：16 token/块、128 维 latent、宽 512、FFN 宽 1280、encoder/decoder 各 2 层；posterior 使用 log variance 并限制在 [-16,8] 以保持数值稳定。CALM 公开脚本主要为 4 token/块，本实验不能称作其同条件复现。

## 训练

```powershell
& D:\Code\venv313\Scripts\python.exe -m stage3.vae.train `
  --data data/prepared-1m --out runs/vae-calm16-z128-20261108-s42 `
  --steps 20000 --batch-size 256 --lr 0.001 --warmup 200
```

训练读取已拼接的 token 流，与 CALM 的块采样形式一致，窗口允许包含 EOS。`prepared-1m` 有约 2.19 亿训练 token，与旧数据使用相同的 8192 词表；dev/test 的故事与 train 分离。每步随机抽 256 个 16-token 块，4096 个目标 token；累计训练 token 含重复采样，不等于不同 token 覆盖量。

每 500 步在固定 4096 个 dev 块上评估：

- `posterior`：真正的后验采样重建，token 准确率、整块全对率、CE 和逐位置指标。
- `mean`：后验均值重建，与采样结果分开。
- `latent`：原始 KL、裁剪后 KL、后验噪声、跨文本 mu 变化和 KL>0.1 的维数。

探索性提前停止条件是后验采样 token 准确率 ≥99.9%、整块全对率 ≥98%，连续两次验证达到；这是本轮目标，不是已取得的成绩，也不是后续语言建模一定成功的保证。

`model.pt` 保存最新模型、优化器、数据采样 RNG 和 CPU/CUDA RNG；`best.pt` 按后验采样 token 准确率优先保存权重。保存先写临时文件再替换。当前 lr 和训练 batch 等设置从原检查点恢复；续训的 `--steps` 是新的总步数。若要改变学习率、训练 batch 或 beta，必须显式使用 `--resume-lr` / `--resume-batch-size` / `--resume-beta`，变化写入 `events.jsonl` 和后续检查点。

```powershell
& D:\Code\venv313\Scripts\python.exe -m stage3.vae.train `
  --resume runs/vae-calm16-z128-20261108-s42/model.pt --steps 30000
```

Ctrl+C 或在运行目录新建 `STOP` 文件，都会在完整一步后验证、保存并退出；续训前移走 STOP 文件。`--stop-after` 仅限制本次运行，不改变原训练设置。

## 独立评估

训练选型只使用 dev。选定版本后，在 test 上用多个后验噪声样本复核；额外报告 2 倍后验噪声的扰动结果，并保存 codec 内容哈希。

```powershell
& D:\Code\venv313\Scripts\python.exe -m stage3.vae.train `
  --evaluate runs/vae-calm16-z128-20261108-s42/best.pt `
  --split test --eval-blocks 16384 --eval-draws 4
```

产物是 `evaluation-test.json`。噪声扰动实验描述重建稳定性，不替代下游先验可学习性与实际生成评估。新 checkpoint 与旧联合后验的结构和维度不同，下游需要按新配置显式接入。

可用 `python -m stage3.vae.samples --checkpoint <best.pt> --split dev` 导出随机 16 块和最先遇到的 32 个不完美重建；原文、采样/均值重建和 token IDs 均保留。错误样本用于诊断，不能当作整体重建率。

下游可用 `stage3.vae.model.load_frozen_codec(path, device)` 加载固定 Q/A；它冻结全部参数（含共享词嵌入）并设为 eval。`encode(blocks)` 返回 **mean、log variance**，与 CALM 源码中的 log standard deviation 参数化不同；抽样使用 `codec.sample(mean, logvar)`。

来源：[CALM AE 实现](https://github.com/shaochenze/calm/blob/main/models/modeling_autoencoder.py)、[配置](https://github.com/shaochenze/calm/blob/main/models/configuration_autoencoder.py)、[原论文](https://arxiv.org/abs/2510.27688)。
