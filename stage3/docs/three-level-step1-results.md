# 三级解码第 1 步：过程与结果（2026-11-04 至 11-05）

设计见 [idea-three-level.md](idea-three-level.md)，实现细节见 [three-level-implementation.md](three-level-implementation.md)。第 14–33 节接缝研究的总结、论文 v2 可补充的内容、进入三级解码的约定见 [reverse-decode-summary.md](reverse-decode-summary.md)。全部是 seed 42 单种子、5000 步的结果（另有注明的除外），RTX 4060 上每步约 0.19 秒。运行目录都在本地的 `runs/three-level/`。

## 结论

1. **能训练起来的版本是条件先验的层级 VAE。** 第一版用 energy score 训练一个独立的采样器 S，结果 H 塌成了常数，S 也不用 H。改成"D 直接读 H、KL 的先验是 p(z | H)"以后，H 正常工作，bound 稳定下降。
2. **capacity 4 比 16 好。** bound 从 2.79 降到 2.52，生成时的评委 CE 从 4.16 降到 3.71。两次 KL 都停在 free bits 的下限上，说明模型自己还想让 z 装得更少。
3. **分工没有按设想形成。** 打乱 H 后 D 的词 CE 只升 0.19，H 用得很少；z 的信息几乎全用在每份最先写的跳跃词（slot 8）上，不是"一份的具体内容"。
4. **衔接处没问题，接合处断了。** 份与份、组与组之间的衔接处（slot 0）不再出现尖峰；但份内第 8 槽的接合处，生成时比普通位置高出约 +2.9，和阶段 2 一样。
5. **接合处断裂的原因已经定位。** 前半段看得见第 8 槽，也在往它靠，但从 slot 0 往右写的过程中逐渐偏离，只有最后一个词在转向，所以接不上。即使后半段换成真实文本，断裂仍有 +3.3。
6. **robust 训练（随机弄乱输入）让结果更差，** 不能修复接合处。
7. **RL 能改变断点，但目前是"绕开"而不是"接上"。** 用逐词信用的 RL，slot 5–9 一带的总断裂约减半；但断点挪到了加权窗口外的 slot 6，重复率升到真实文本以上，后半段为真实文本时仍接不上（[第 8 节](three-level-step1-results/02-rl-and-diagnostics.md)）。
8. **逐词倒序（g=1）有同样的问题，断点在 slot 0**（[第 9 节](three-level-step1-results/02-rl-and-diagnostics.md)）。
9. **压平逐槽曲线的 RL 第一次让模型真正接上了一部分。** 只训练 D、加上对原模型的 KL 之后，断点降了约三分之一，没有挪位置，也没有套话；后半段固定为真实文本时也接得更好，换一个不同架构、不同数据的评委，结论不变。g1 的 slot 0 同样下降。但断点仍在，g8 训练到 500 步左右就停住了（[第 10 节](three-level-step1-results/02-rl-and-diagnostics.md)）。
10. **瓶颈不是 KL，而是前面的词几乎不看右边。** KL 放松 5 倍，结果不变。直接测量显示，前半段对后半段的依赖几乎全部集中在最后两个槽；写偏时，熵也不会越写越低。RL 让它整体上多看了一点后半段（[第 11 节](three-level-step1-results/02-rl-and-diagnostics.md)）。
11. **只弄乱左边的 robust 训练让前半段变乱，整体更差**，但它逼 D 的前半段读 z，依赖涨了 6–15 倍（[第 12 节](three-level-step1-results/02-rl-and-diagnostics.md)）。
12. **模型自己的分布里有能接上的补全。** 写偏 2–4 个词后，从 64 条里挑一条，slot 8 的断裂能降六七成；接得上的补全是逐步拐回来的；只剩 2 个槽时就太晚了（[第 13 节](three-level-step1-results/02-rl-and-diagnostics.md)）。
13. **RLVR（接上了奖励 1）把 A1 的 slot 8 压得最多（+3.28 → +2.29），但成本挪到了判定窗口外的 slot 7**（+2.13 → +2.59）；前面的词仍然不提前拐，成功率只从 35% 升到约 39%（[第 15 节](three-level-step1-results/03-rlvr-dagger-two-stream.md)）。
14. **DAgger（自己的 best-of-32 当专家）让 slot 2–5 对后半段的依赖涨了 60–75%，方向对了，但接合处只改善 0.3，bound 变差 0.07**（[第 16 节](three-level-step1-results/03-rlvr-dagger-two-stream.md)）。四种方法都只改善 0.3–1.0 nat，限制可能在结构上。
15. **去掉 z，换成阶段 2 的双流 transformer：断点的表现完全一样，所以问题在解码器本身。RLVR（判定窗口 slot 6–9）让 slot 6–8 一起下降，曲线方差减半，slot 3–6 对右边的依赖涨了 25–55%，写偏时的熵也开始提前下降**。这是到目前为止最干净的结果，方向就是我们要的：从前面开始就朝着把两边接上去写。还没做到的是 slot 0–2，它们对右边的依赖只涨了 7–17%，接合处也还没压平（[第 17 节](three-level-step1-results/03-rlvr-dagger-two-stream.md)）。
16. **只用 k = 0、或者让 δ 自适应，都没有帮助**：二值 RLVR 停在"slot 8 比普通槽高出约 +2"，只压掉了原断裂的 15–27%，训练 500 步后接上率就不再上升（[第 18 节](three-level-step1-results/03-rlvr-dagger-two-stream.md)）。
17. **锚损失确实在拦着模型读右边**：锚从 1 降到 0，slot 0 对右边的依赖从 0.32 升到 0.51，slot 4 从 1.06 升到 1.74。但接合处没有更平，成本又被挪到了判定窗口外的 slot 5。这是第三次看到：**只要奖励有固定窗口，成本就会被挪到窗口外**（[第 19 节](three-level-step1-results/03-rlvr-dagger-two-stream.md)）。
18. **Haiku 当评委：能看出断点**（真实 8.5 分，模型写的约 3.4 分，三分之二被判断开），**但它认为 RL 写的前半段和原模型一样讲不通**。它的分数与小评委量出的接合处断裂只有弱相关（−0.2），小评委上的改进可能有一部分只停留在表面（[第 20 节](three-level-step1-results/04-llm-judge-rlaif.md)）。
19. **Haiku 的打分很稳定**（重测 Spearman 0.85）。**RLAIF 第一轮被钻了空子**：奖励模型（2400 条 Haiku 标注，相关 0.55）给 RLAIF 的分数比真实文本还高，Haiku 却只给 3.8 分，策略学会了反复插入 "explore" 这类词。Haiku 认可 RLVR（锚 0.3）的部分进步：3.4 → 4.1 分，判为断开的比例从 64% 降到 54%（[第 21 节](three-level-step1-results/04-llm-judge-rlaif.md)）。
20. **RLAIF 第二轮把作弊样本当负例重训奖励模型，再加大 KL、加上重复惩罚，作弊被压住了**，但 Haiku 分数（3.94）与 RLVR（4.14）打平。几种 RL 都只把断开比例从 64% 降到 52–56%；剩下的大多是语义错误，可能是小模型本身的能力上限（[第 22 节](three-level-step1-results/04-llm-judge-rlaif.md)）。
21. **断点主要是训练量问题。** RL 的底座只见过 41M token。同样的小模型训练量乘以 4，Haiku 分数就从 3.40 升到 4.04，与最好的 RL 持平；512×8 模型在全量数据上训 164M token，得 4.98，判为断开的比例降到 40%，远超所有 RL 的 +0.4–0.7（[第 23 节](three-level-step1-results/05-training-amount.md)）。
22. **底座严重欠训练**：约 725 万参数，按 Chinchilla 约需 1.45 亿 token，实际只见过约 1850 万不同的 token（约 1/8）。在全量数据上无放回地完整跑一个 epoch（2.2 亿 token）后，同样的 256×6 的 Haiku 分从 3.40 升到 4.52，判为断开的比例从 64% 降到 40%，与 512×8 的 wide-1m 持平。接合处整体下降，但凸起的相对高度和 RLVR 一样（+1.5），模型仍察觉不到自己写偏（[第 24 节](three-level-step1-results/05-training-amount.md)）。
23. **训练量和 RL 在小评委下叠加，在 Haiku 下不叠加**：在 1 个 epoch 的底座上重做 RLVR，凸起从 +1.51 压到 +0.80（所有方法中最低），在自己写的前缀上也开始收拢；但 Haiku 分 4.46，与底座的 4.52 持平。当时的解释是验证器 s42 已经比策略弱（[第 25 节](three-level-step1-results/05-training-amount.md)）。
24. **换成强得多的验证器也一样**：用 512×8、全量数据训练的从左往右模型当奖励，Haiku 分仍是 4.52，与底座持平，小评委看到的收益反而更小。所以问题不在验证器强弱：逐词 NLL 奖励的是接合处附近的词接得顺，底座练够以后剩下的错主要在意思上，这种奖励推不动。到目前为止，只有训练量和规模明显推动了 Haiku 分（[第 26 节](three-level-step1-results/05-training-amount.md)）。
25. **第三方建议的两个小规模实验（[第 27 节](three-level-step1-results/06-third-party-tests.md)）**：(1) 尾部采样是最大的单一因素，底座改用 top-p 0.9 就 +1.45，RLVR 的作用大约等于砍掉尾部；模型看不到的后文造成的扣分很小；同规模 causal 续写也比真实低 0.7，填空的额外负担约 0.85。(2) best-of-16：单条合格 25%，但每个上下文的 16 条里都有合格的；按强评委 NLL 选和按 Haiku 选复核结果一样好，同一上下文内 NLL 与 Haiku 的相关为 −0.56。下一步值得做筛选后的蒸馏或偏好训练。top-p 0.8 + top-k 20 和 top-p 0.9 基本一样。另外，Haiku 不同批次之间有约 0.7 分的标尺偏移，第 21–26 节跨批次的模型比较要按这个误差理解。
26. **逐词倒序（g = 1）是按段倒序的镜像：断点在最后写的 slot 0（左缝）。训练量同样有效，但训练量 + top-p 之后仍远不如按段倒序**（[第 28 节](three-level-step1-results/07-token-reverse.md)）：1 个 epoch 把 A1 的 slot 0 多余 NLL 从 +4.6 压到 +2.75，top-p 0.9 只再降到 +2.4（片段内部倒是清干净了）。Haiku 在同一批里给 g = 1 4.20 分、g = 8 6.10 分（−1.90 ± 0.86），判为断开 55% vs 20%，左缝断开 40% vs 0%。所以"训练量 + 截断采样能大部分解决"只对按段倒序成立。本地 Qwen3.5-4B 当评委分辨力不够（与 Haiku 相关 0.34–0.40），只能当旁证。
27. **但 RLVR 在逐词倒序上明显有效**（[第 29 节](three-level-step1-results/07-token-reverse.md)）：同样的 RLVR（判定窗口改为整段 slot 0–9）配合 top-p 0.9，Haiku 从 4.15 升到 5.50（+1.35 ± 0.52），判为断开 55% → 10%，左缝断开 35% → 5%，与 g = 8 底座加 top-p 的差距缩小到跨批误差以内。在 g = 8 的 1 个 epoch 底座上同样的 RLVR 没有效果。可能是 g = 1 的左缝还剩很多形式上的断裂，正是逐词 NLL 奖励能抓到的。top-p 收紧到 0.8 再加约 0.5 分，RLVR + top-p 0.8 判为断开只剩 20%。自由生成有变得套路化的迹象（4-gram 重复 0.49% → 0.86%）。
28. **让模型整块写 16 个词、把转向距离从 8 加到 16，左缝并没有接得更好**（[第 30 节](three-level-step1-results/07-token-reverse.md)）：slot 0 的多余 NLL 反而升高 0.26–0.48 nat（底座 top-p 0.9：+2.40 → +2.66），成本仍集中在最后写的那个词。模型看得到左缝那一侧，但不会为最后一个词提前留余地；断裂不是距离不够造成的。
29. **在整块重写上做 RLVR，也没有学会提前留余地**（[第 31 节](three-level-step1-results/07-token-reverse.md)）：奖励取整块平均时，模型把片段内部写得比真实文本还好猜来拉低均值（slot 0 +2.28，不如 A1 训练的 +1.99）；奖励只看 slot 0–3 并加整块护栏后，slot 0 +1.95，和 A1 训练持平。GRPO 给整段同一个优势，信号太稀；下一步是逐词信用分配（语义价值函数）或先检验 RL 的收益是否来自早写的词。
30. **加上语义价值函数做逐词信用分配后，左缝明显变好**（[第 32 节](three-level-step1-results/07-token-reverse.md)）：价值函数是从策略复制的双流 Transformer 加标量头，回归写完后 slot 0–3 的多余 NLL；用它的 GAE 优势代替 GRPO 组基线，同样的奖励和步数下，整块重写的 slot 0 从 +1.95 降到 +1.46（top-p 0.9），比之前最好的 RLVR 低约 0.5 nat，片段内部没有变套路。价值函数显示收益主要来自最后几步（slot 3–0），不是长距离规划。
31. **但 Haiku 看不出 critic 比 A1 版 RLVR 好**（[第 33 节](three-level-step1-results/07-token-reverse.md)）：整块重写、同批配对，critic − A1 版 RLVR +0.05 ± 0.69，两者都比底座高约 0.8 分（判为断开 45% → 15–20%）。分叉检验（从同一中间状态分叉采样，直接估计 E[Δ | 已写部分]）显示：价值函数只用上了可解释部分的 1/5 到 1/2，还很弱；但左缝主要由最后 6–8 步决定，slot 15–8 写完时只决定了 2–5%，可供长距离规划的空间本来就小。
32. **阶段性结论（2026-11-06，RL 暂停）：接缝断裂是可以靠学习压平的问题，不是信息问题。** 断点处的词两边都看得见（slot 0 对上一块的依赖 KL ≈ 3.8），缺的不是信息，而是"前面的词没给最后一个词留余地"。这一点每加一种学习信号都会往下压：训练量把 g = 1 的 slot 0 从 +4.6 压到 +2.75，RLVR 再压到 +1.7–2.0，逐词信用分配到 +1.46；Haiku 上判为断开从 55% 降到 10–20%。与之对照，阶段 2 的信息代价（被丢掉的依赖）和 teacher forcing 下的排序代价（约 0.26–0.29 nat）都不随训练量变化。还没压平的部分：Haiku 均分仍比真实文本低约 2–3 分，片段内部的语义错误是这个 725 万参数小模型本身的问题。
33. **论文 v2 的补充实验：结论不变，数字收窄**（[第 34 节](three-level-step1-results/08-paper-v2-fill.md)）。Haiku 扩到 60 个新上下文后，结论 26 的 g1 − g8 均分差 −1.90 缩到 −0.22 ± 0.33；稳的差别是断开比例 35% 对 15%（配对 14 对 2，p ≈ 0.004）。order-only 跑满 1 个 epoch 的排序代价 0.244，和论文其它设置相同。样本里 \sfill 比 causal 差 0.48–0.65 judge nats（三个评委），用论文自己的评委是 0.57，论文 20k 步是 0.70；变小来自过拟合的 20k 步 causal 基线，不是 \sfill 变好了（3.05 对 3.04）。第二个种子复现了全部结论。
34. **全部调度跑满 1 个 epoch，排名不变，差距变大**（[第 35.4 节](three-level-step1-results/08-paper-v2-fill.md)）：丢掉两词以内依赖的 \fwd、\delayed、\landing、\fwd 7.00 相对 causal 的代价全都上升（\delayed 0.508 → 0.551），保住近邻依赖的 \sfill、\rev 全都下降（\rev 0.330 → 0.293）。只有一个种子。

## 分页

| 页 | 节 | 内容 |
|---|---|---|
| [层级 VAE、生成质量与接合处](three-level-step1-results/01-vae-and-junction.md) | 1–7 | 第一版：energy score 训练的采样器（已放弃）；第二版：条件先验的层级 VAE（现行版本）；生成质量；H 和 z 各承担了什么；接合处实验；robust 训练（`--robust`）：更差；附：window 实验中与此相关的结果（2026-11-03） |
| [RL 微调、依赖测量与 best-of-N](three-level-step1-results/02-rl-and-diagnostics.md) | 8–13 | RL 微调（`stage3.three_level.rl`，2026-11-05）；逐词倒序（g=1）的基础模型；压平逐槽曲线的 RL（2026-11-05）；KL 是不是瓶颈；前半段从哪里开始拐（2026-11-05）；有针对性的 robust 训练（`--drift-front 0.5`）：前半段变乱，整体更差；best-of-N 可行性测试（`stage3.three_level.best_of_n`） |
| [RLVR、DAgger 与阶段 2 双流模型](three-level-step1-results/03-rlvr-dagger-two-stream.md) | 14–19 | RLVR 的设计（接上了就奖励，没接上就惩罚）；RLVR 第一轮（`stage3.three_level.rlvr`，δ = 0.5）：成本从 slot 8 挪到了 slot 7；DAgger：k > 0 的状态上用自己的 best-of-32 当专家（`stage3.three_level.dagger`）；去掉 z：阶段 2 双流 transformer 上的 RLVR（`stage3.two_stream.rlvr`）；阶段 2 RLVR：只用 k = 0，以及自适应 δ（目标：完全压平接合处）；阶段 2 RLVR：锚损失的强弱（锚权重 1 / 0.3 / 0） |
| [Haiku 评委与 RLAIF](three-level-step1-results/04-llm-judge-rlaif.md) | 20–22 | 大模型当评委的试点（Haiku，`stage3.two_stream.llm_pilot`）；RLAIF 第一轮：Haiku 标注 → 奖励模型 → RL（`stage3.two_stream.rlaif`）；RLAIF 第二轮：把作弊样本当负例，再加大 KL 和重复惩罚 |
| [训练量、1 个 epoch 的底座与验证器强弱](three-level-step1-results/05-training-amount.md) | 23–26 | 断点主要是训练量问题：不同规模的模型在 Haiku 下的表现；加训练量：256×6 在全量数据上完整跑一个 epoch（2026-11-05）；在 1 个 epoch 的底座上重做 RLVR（2026-11-06）；验证器太弱了吗？换成更强的验证器重做（2026-11-06） |
| [第三方建议的两个实验](three-level-step1-results/06-third-party-tests.md) | 27 | 第三方建议的两个实验：小规模测试（2026-11-06） |
| [逐词倒序（g = 1）](three-level-step1-results/07-token-reverse.md) | 28–33 | 逐词倒序能不能同样解决：训练量 + top-p；本地 Qwen 评委及其分辨力；逐词倒序上的 RLVR；整块重写、转向距离 16；整块 RLVR；语义价值函数做逐词信用分配；Haiku 复核与分叉检验（2026-11-06） |
| [论文 v2 的补充实验](three-level-step1-results/08-paper-v2-fill.md) | 34–35 | Haiku 扩到 60 个上下文；causal 1 个 epoch 的自由生成与样本里的排序代价；order-only 1 个 epoch；第二个种子；RL 模型的似然与样本；全部调度的 1 个 epoch 代价（2026-11-06/07） |

## 还缺的对照

- 同设置下的 causal-r8、forward8-r8（`stage3/scripts/run_three_level.bat`，需要把 capacity 改成 4）；
- 不带 z 的对照；
- capacity 1 或 0，看 z 的自然大小；
- 更长的序列（groups 4 到 6），给 H 留出可以携带的长程信息；
- 多种子（基础模型和 RL 都只有一个）。

## 复现

```powershell
# 训练
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.train --schedule reverse --stagger 8 --segment 8 --capacity 4
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.train --schedule reverse --stagger 8 --segment 8 --capacity 4 --robust
# 生成与评委打分（--temperature 0.8 或 0.6 用来做温度对比）
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.samples --runs reverse8g8-r8-zgroup-w1-cap4-s42 --z prior posterior --out runs/three-level/samples-cap4.json
# 接合处实验
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.junction --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42
# RL 微调（第 8 节两轮，当时锚会更新所有层，现在要加 --train all；目录名里没有 -all）
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.rl --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42 --train all --steps 1000
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.rl --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42 --train all --credit token --junction-weight 4 --steps 2000
# 压平曲线的 RL（第 10 节）：g8、g1 各一轮，再用 s43 和 wide-1m 两个评委评估（在 Git Bash 里运行）
bash stage3/scripts/run_rl_profile.sh
# 接合处实验换成 wide-1m 评委
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.junction --run runs/three-level/<run> --judge runs/schedule-mask-wide-1m/causal-s42
# KL 放松 5 倍的对照（第 11.1 节，在 Git Bash 里运行）
bash stage3/scripts/run_rl_kl.sh
# 前半段对后半段的依赖（第 11.2 节）
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.dependence --runs reverse8g8-r8-zgroup-w1-cap4-s42 reverse8g8-r8-zgroup-w1-cap4-s42-rl-tok-pv2-kl0.1-a1-s7 reverse8g8-r8-zgroup-w1-cap4-s42-rl-tok-jw4-a1-s7 --out runs/three-level/dependence.json
# 有针对性的 robust 训练及其评估（第 12 节，在 Git Bash 里运行）
bash stage3/scripts/run_drift_front.sh
# best-of-N 可行性测试（第 13 节）
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.best_of_n --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42 --out runs/three-level/best-of-n-cap4.json
# RLVR（第 14、15 节）：先选 δ，再训练和评估（在 Git Bash 里运行）
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.rlvr --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42 --calibrate 16
bash stage3/scripts/run_rlvr.sh
# DAgger（第 16 节，在 Git Bash 里运行）
bash stage3/scripts/run_dagger.sh
# 去掉 z：阶段 2 双流 transformer 上的 RLVR（第 17 节，在 Git Bash 里运行）
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlvr probe --runs runs/schedule-mask/reverse8g8-s42
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlvr calibrate --run runs/schedule-mask/reverse8g8-s42
bash stage3/scripts/run_two_stream_rlvr.sh
# 只用 k = 0 与自适应 δ（第 18 节，在 Git Bash 里运行）
bash stage3/scripts/run_two_stream_k0.sh
# 锚权重 0.3 和 0（第 19 节，在 Git Bash 里运行）
bash stage3/scripts/run_two_stream_anchor.sh
# Haiku 试点（第 20 节）：生成样本；打分由不带上下文的 Haiku 子代理完成，写到 scores.jsonl
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.llm_pilot make --runs runs/schedule-mask/reverse8g8-s42 runs/schedule-mask-rl/reverse8g8-s42-rlvr-d0.5-kl0.1-a0.3-s7 --out runs/llm-judge/pilot
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.llm_pilot analyze --dir runs/llm-judge/pilot
# RLAIF（第 21 节）：标注样本 → Haiku 子代理打分（scores_XX.jsonl）→ 合并 → 奖励模型 → RL 与评估
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlaif make --runs <8 个来源模型> --out runs/llm-judge/label
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlaif merge --dir runs/llm-judge/label
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlaif train-rm --dir runs/llm-judge/label
bash stage3/scripts/run_two_stream_rlaif.sh
# RLAIF 第二轮（第 22 节）：label2 由 Haiku 子代理打分后
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlaif merge --dir runs/llm-judge/label2
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlaif train-rm --dirs runs/llm-judge/label runs/llm-judge/label2
bash stage3/scripts/run_two_stream_rlaif2.sh
# 规模对比（第 23 节）：4 个更大或练得更久的模型的 A1 重写，由 4 个 Haiku 子代理打分
& D:\Code\venv313\Scripts\python.exe -m stage3.two_stream.rlaif make --split dev --seed 57 --contexts 50 --versions 0 --runs runs/schedule-mask-long/reverse8g8-s42 runs/schedule-mask-wide/reverse8g8-s42 runs/schedule-mask/reverse16g8-s42 runs/schedule-mask-wide-1m/reverse16g8-s42 --out runs/llm-judge/scale
# 加训练量（第 24 节）：256×6 在 prepared-1m 上完整跑 1 个 epoch，再评估（在 Git Bash 里运行）
bash stage3/scripts/run_epoch_1m.sh
# 在 1 个 epoch 的底座上重做 RLVR（第 25 节）
bash stage3/scripts/run_epoch_rlvr.sh
# 换成更强的验证器（第 26 节）
bash stage3/scripts/run_epoch_rlvr_wide.sh
# 第三方建议的两个实验（第 27 节）：先训练同预算的 causal 基线，再生成样本，交给 Haiku 后汇总
python -m stage2.mask.train --schedule causal --data data/prepared-1m --epochs 1 --out runs/schedule-mask-1m
python -m stage3.two_stream.fill_eval make1 --reverse runs/schedule-mask-1m/reverse8g8-ep1-s42 runs/schedule-mask-rl/reverse8g8-ep1-s42-rlvr-d0.5-kl0.1-a0.3-s7 --causal runs/schedule-mask-1m/causal-ep1-s42 --out runs/llm-judge/fill
python -m stage3.two_stream.fill_eval make2 --dir runs/llm-judge/fill
python -m stage3.two_stream.fill_eval pick2 --dir runs/llm-judge/fill   # 在 b_XX 打完分之后
python -m stage3.two_stream.fill_eval analyze --dir runs/llm-judge/fill
# 逐词倒序的基础模型（第 9 节）
& D:\Code\venv313\Scripts\python.exe -m stage3.three_level.train --schedule reverse --stagger 8 --capacity 4
```

[第 1 节](three-level-step1-results/01-vae-and-junction.md)（第一版）的模型已被现行代码替换，不能用现行代码加载。第一版的代码在 git 中尚未提交，只保留在本文档的描述里。[第 4 节](three-level-step1-results/01-vae-and-junction.md)"H 和 z 各承担了什么"是一次性诊断，没有单独的脚本。
