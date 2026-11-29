# 倒序错开解码的接合处断裂：现状说明（供第三方评估，2026-11-06）

这份说明写给不了解本项目的评估者。想请你判断：我们针对"接合处断裂"做的这一系列尝试，是不是已经走进了死胡同；如果是，问题出在哪里，下一步该往哪走。

## 1. 一句话概括

我们的并行解码方案里，每块 16 个词的前半段（8 个词）要等后半段写完以后再写，前半段必须同时接上左边已写好的文字和右边已写好的后半段。小模型写出来的前半段经常接不上右边。我们试了约十种训练方法（RL、DAgger、best-of-N、robust 训练、LLM 评委的 RLAIF 等），用小语言模型当评委时都有改善。但用 Claude Haiku 判断语义时，在练够的底座上，所有 RL 的改善都归零了。目前唯一明显有效的是加训练量。

## 2. 背景：我们在做什么

**目标**：在不改动 KV cache、不需要草稿和验收的前提下，让语言模型一次写多个词。

**做法（阶段 2，已写成论文）**：

- 文本切成每块 16 个词，相邻块错开 8 步起步，所以同时有两块在写。
- 如果块内从左往右写，下一块的第一个词就看不到上一块的结尾（这里叫"衔接处"），损失最大。
- 所以块内改成倒序：本文研究的调度是 **reverse8g8**。每块分成两段，每段 8 个词：先从左往右写后半段（slot 8–15），再从左往右写前半段（slot 0–7）。这样衔接处（slot 0）最后写，能看到上一块的结尾。
- 结果：衔接处的断裂基本消失。剩下的代价约 0.25 nat/词，集中在每块最先写的那个词（slot 8，"跳跃词"）上。生成 112 个词只需 64 个串行步（每步 1.75 个词）。

**模型和数据**：

- XLNet 式的双流 Transformer：attention mask 表达"谁比谁先生成"，训练时直接用 teacher forcing 的 CE。
- 主模型 256 维 × 6 层，约 725 万参数，词表 8192。
- 数据是 TinyStories：`prepared` 子集 2200 万 token，全量 2.2 亿 token。
- 一张 8 GB 笔记本 GPU；单种子。

**阶段 3**：在此之上加了块级潜变量 z（层级 VAE），想让 z 承担块的内容。结果发现了本文的问题。去掉 z、回到阶段 2 的模型，问题完全一样，所以问题在解码器本身，与 z 无关。

## 3. 问题：接合处断裂

**定义**：前半段（slot 0–7）是最后写的，它要接上两边：左边是上一块的结尾，右边是本块已经写好的 slot 8 开始的后半段。这本质上是**一个右侧固定的 8 词填空**（fill-in-the-middle）。

**teacher forcing 下没有问题**：1 个 epoch 模型在开发集上的逐槽 CE 如下。前半段因为同时看得到两边，CE 很低；slot 8 只能看到上一块，相当于提前 8 个词预测，所以 CE 高。

| slot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10–15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CE | 1.67 | 1.60 | 1.58 | 1.51 | 1.43 | 1.26 | 1.08 | 0.84 | 5.11 | 2.83 | 2.26 → 1.85 |

**生成时断了**：

- 测法（"A1 测试"）：取真实文本，后半段保持真实，让模型重写前半段。再用一个单独训练的从左往右模型（评委）给每个位置打 NLL，看比真实前半段多出多少。
- 多出的部分在 slot 6–8 鼓起一个包。原底座：slot 0–3 平均多 +1.4，slot 8 多 +3.5（宽评委）。
- 原因：
  - 前半段从 slot 0 开始只顺着左边写，越写越偏；
  - 只有最后一两个词在往右边拐；
  - 直接测量，前半段对后半段的依赖几乎全集中在 slot 6–7；
  - 在自己写偏的前缀上，模型并不比在真实前缀上更不确定，它察觉不到自己写偏了。

**我们想要的**：模型从第一个词起就朝着把两边接起来去写，接合处完全压平。我们不想要"写偏了再拐回来"。

## 4. 两种评委

- **小评委**：从左往右的语言模型，看逐词 NLL。
  - s42、s43：256×6，在 2200 万 token 上训练。
  - wide：512×8，在全量数据上训练，开发集 CE 1.56。
  - 用它们算每个 slot 多出的 NLL，以及"slot 8 比 slot 0–3 高出多少"（下文叫"凸起"）。
- **Haiku**：一个不带上下文的 Claude Haiku 子代理读整段，只给标出的 8 词片段和它两侧的接缝打 0–10 分；如果片段和后文接不上，最多 3 分。
  - 每个模型用同一批 50 个开发集上下文。
  - 重测一致性 Spearman 0.85。
  - 真实文本平均 8 分左右。
  - Haiku 分和小评委量出的断裂：试点（150 条）时只有弱相关（−0.2）；在第 7 节这批样本上（4 个模型共 200 条），片段后两个词多出的 NLL 与 Haiku 分的 Spearman 是 −0.44，中等相关。

## 5. 试过的方法

除特别说明外，都在 256×6 的模型上做。

| 方法 | 做法 | 结果 |
| --- | --- | --- |
| robust 训练 | 训练时随机弄乱输入 | 更差 |
| 只弄乱前半段的 robust 训练 | 前半段输入换成模型自己的样本 | 接合处降了，但前半段变乱（真实标签接在被换掉的前缀后面就不对了） |
| 压平逐槽曲线的 RL | 按各槽多出的 NLL 加权；只训练解码器，加对原模型的 KL | 凸起降约 1/3，500 步后停住 |
| 放松 KL | KL 系数缩小 5 倍 | 不变，瓶颈不在 KL |
| best-of-N | 从模型自己的 64 个补全里挑最好的 | 写偏 2–4 个词后还能挑到接得上的，断裂降六七成；说明模型的分布里有好补全，但这不是训练方法 |
| RLVR | 判定窗口内 NLL 与真实相差 < δ 就奖励 1，否则 0 | slot 8 降了，但代价被挪到判定窗口外（三次：挪到 slot 7、6、5） |
| DAgger | 自己的 best-of-32 当专家，监督学习 | 中间几个槽对右边的依赖涨 60–75%，接合处只改善 0.3，开始过拟合 |
| 只用 k = 0、自适应 δ | — | 没有帮助 |
| 去掉锚损失 | 不再把模型拉回 teacher forcing | 更多地读右边，但接合处没有更平 |
| RLAIF | 2400 + 600 条 Haiku 标注训练奖励模型，再做 RL | 第一轮被钻空子（反复插入 "explore"）；第二轮修好了，但 Haiku 分与 RLVR 打平 |
| 加训练量 | 同样的 256×6，在全量数据上无放回完整跑 1 个 epoch（2.2 亿 token） | Haiku 分大幅上升，见下表 |
| 新底座上的 RLVR | 两种验证器：s42，以及强得多的 wide | 小评委：凸起减半；Haiku：不变 |

## 6. 关键数字

| 模型 | 训练量 | 凸起（wide 评委） | Haiku 平均分 | 判为断开（≤3 分） |
| --- | --- | ---: | ---: | ---: |
| 真实文本 | — | 0 | 8.00 | 0% |
| 原底座 | 4100 万 token（2200 万的子集） | +2.07 | 3.40 ± 0.30 | 64% |
| 原底座 + RLVR | 同上 | +1.40 | 4.14 ± 0.37 | 54% |
| 原底座，训练 4 倍长 | 1.64 亿 token（同一子集看 7.5 遍） | — | 4.04 ± 0.38 | 52% |
| **1 个 epoch** | 2.2 亿 token，全量，不重复 | +1.51 | **4.52 ± 0.34** | **40%** |
| 1 个 epoch + RLVR（s42 验证器） | 同上 | **+0.80** | 4.46 ± 0.38 | 44% |
| 1 个 epoch + RLVR（wide 验证器） | 同上 | +0.96（wide 不独立） | 4.52 ± 0.35 | 50% |
| 512×8，另一种调度（reverse16g8） | 1.64 亿 token，全量 | — | 4.98 ± 0.40 | 40% |

按上下文配对的差值：

- 1 个 epoch − 原底座：+1.12 ± 0.39。
- RLVR 在原底座上：+0.74 ± 0.38。
- RLVR 在 1 个 epoch 底座上：−0.06 ± 0.40（s42 验证器），+0.00 ± 0.33（wide 验证器）。

## 7. 实际样本

> **更正（第三方指出后核对，2026-11-06）**：模型写前半段时，右边**只看得到紧挨着的 8 个 token**（本块后半段），下一块完全不可见。但给 Haiku 的样本、下面的例子和 Claude 的盲填，都给出了右边几十个词。所以下文凡是依赖这 8 个 token 之外的后文的判断，对模型都不公平，已在相应位置标出。第 4–6 节的 Haiku 分数也是在这种"全文视图"下打的，混进了模型看不到的后文造成的扣分。第 27 节的实验会分开评"模型可见范围内的接合"和"全文一致性"。

下面每组的左右文字是真实的，⟦ ⟧ 里是各模型重写的前半段。方括号里是 Haiku 的分数（全文视图）。

**例 1**：…Her mom said, "Don't worry, we can fix it. We just need ⟦ ⟧ back together." So, they searched for all the pieces and put them in the shape of a ball.

| 来源 | 片段 | Haiku |
| --- | --- | ---: |
| 真实 | to find all the pieces and put them | 9 |
| 1 个 epoch | to go to the store and buy a | 2 |
| + RLVR（s42） | to go to the store and buy it | 2 |
| + RLVR（wide） | to go to the store and buy the | 2 |

**例 2**：…it began to rain. Lily was very sad because she thought they would have to leave. But then, a ⟦ ⟧ it over their heads. They were safe and dry under the umbrella.

| 来源 | 片段 | Haiku |
| --- | --- | ---: |
| 真实 | man with a big umbrella came and waved | 8 |
| 1 个 epoch | group of kids helped up and they hung | 4 |
| + RLVR（s42） | big gust came and landed very hard on | 3 |
| + RLVR（wide） | group of kids helped up and they pushed | 2 |

**例 3**：…As her father kissed her forehead, she felt so loved. ⟦ ⟧ pleased with her willingness to listen, but also with her humble heart.

| 来源 | 片段 | Haiku |
| --- | --- | ---: |
| 真实 | Rose knew that her father was not only | 7 |
| 1 个 epoch | The little girl knew that. She was | 7 |
| + RLVR（s42） | The little girl, she. She was | 1 |
| + RLVR（wide） | The little girl thanked her. She was | 4 |

**例 4**：…From that day on, Timmy and Mittens went on many more adventures together. Timmy ⟦ ⟧ , they can still be a great friend.

| 来源 | 片段 | Haiku |
| --- | --- | ---: |
| 真实 | learned that even though someone may look scary | 7 |
| 原底座 | learned that cr yoga ornaments can be important | 1 |
| 1 个 epoch | learned that even yoga ornaments are just important | 2 |
| + RLVR（s42） | learned that even though ornaments hurt your ears | 2 |

**例 5（加训练量修好的）**：…So the rabbit hopped and hopped, until he came across a ⟦ ⟧ looks perfect!" He grabbed the carrot and took a big bite.

| 来源 | 片段 | Haiku |
| --- | --- | ---: |
| 真实 | long carrot. He thought, "This | 9 |
| 原底座 | little jump out of the big brown fur | 1 |
| 1 个 epoch 及两个 RLVR | big carrot. He thought, "That | 8–9 |

**例 6（RL 修好了句子的接法，没修好内容）**：…The worker gave the girl some instructions. He said "You ⟦ ⟧ very delicate and can tear easily." He smiled and said "Let's start folding!"

| 来源 | 片段 | Haiku |
| --- | --- | ---: |
| 真实 | need to be careful. This paper is | 9 |
| 1 个 epoch | can draw this and I will be very | 3 |
| + RLVR（s42） | can draw this and I think it is | 4 |

1 个 epoch 的版本接出来是 "I will be very very delicate and can tear easily"：重复了 very，主语也错了。RLVR 只改了末尾三个词，句子变成 "You can draw this and I think it is very delicate and can tear easily"，语法通了。之前说"开头的 draw 和后文的纸、折纸对不上"是不公平的：纸和折纸都在模型看不到的后文里。只看可见的 8 个 token，RLVR 的版本是通顺的。

**从样本里看到的规律**（共看了 14 个上下文；其中约一半 1 个 epoch 的模型写得基本可以，例如 "But then he saw ⟦something amazing. The noise was a big⟧ green frog!"）：

0. **最常见的失败形状是"顺着左边的通用开头 + 末尾几个词硬接到右边"。** 开头写的是左边最常见的续写（"You can draw this"、"to go to the store and buy"、"it's okay"），没有预先引入右边要用到的东西（例 1 的 put；纸和伞在模型看不到的后文里，不算）；写到最后几个词，再找一个能在语法上接上右边的过渡（"I think it is"、"buy it"）。右边需要的内容恰好和通用开头兼容时，结果就不错；需要片段先引入某个特定东西时，就失败。

下面"多出的 NLL"是评委给这个词的 NLL 减去真实片段时同一个词的 NLL，单位 nat。

1. **接缝在逐词 NLL 上大多也没有接通。**
   - 在这 50 个上下文上，片段后第一个真实词（slot 8）平均仍多出：1 个 epoch +3.2（wide）/ +2.3（s43）；+RLVR（s42）+2.1 / +1.2。
   - 例 1：1 个 epoch 写 "buy a / back"，"back" 多出 14.5。RLVR 改成 "buy it / back"，"buy it back" 局部像个短语了，"back" 降到 +4.0，但评委仍然觉得很意外。
   - 例 2：各模型的 "hung / it over" 里，"it" 和 "over" 各多出 4–6。
2. **只有少数例子是"逐词接通了、意思不通"**：例 3 的 "She was / pleased"，"pleased" 只多出约 1（s43 下甚至比真实更低），但按后文，高兴的应该是父亲，不是女孩自己。
3. **RL 有时把代价挪进片段内部**：
   - 例 4 的 RLVR 版本，接缝处的 ", they" 已经接通（−0.6、+0.1），但片段中间的 "hurt" 多出 9.6；
   - 例 2 的 RLVR 版本，"very hard" 多出 6.2 和 3.7。
   - 在 2560 个样本的 A1 测试里，slot 5 平均没有上升，所以这不是系统性的挪位，但在个别样本里很明显。
4. **片段的内容从第一个词起就只顺着左边定了**，右边要求的意思没有被规划进去：
   - "back together" 要求动词是 put；
   - ~~后文的 "under the umbrella" 要求片段里先引入一把伞~~（更正："under the umbrella" 在可见的 8 个 token 之外，模型看不到）；
   - "her willingness" 要求主语是父亲。
   RL 主要改的是末尾一两个词，让下一个词在语法上变得可能（"buy it back"、"even though …, they can"），但内容依然讲不通。
5. **一部分错误来自采样尾部**：采样是温度 1、没有截断（没有 top-p/top-k）。各模型用同一个随机种子，所以两个不同的模型都抽到了 "yoga ornaments"，另一个上下文里三个模型都以 "The reach…" 开头。这类低概率词一旦出现在 slot 0，后面就修不回来。
6. 1 个 epoch 的模型和它的两个 RL 版本，很多时候写出几乎一样的片段：随机数相同，RL 只把概率挪动了一点点。

**自己做一遍（Claude 盲填 5 题）**：从没看过的上下文里随机抽 5 个，遮住 8 个 token，先把答案写进文件，再揭晓。

> **更正**：Claude 盲填时看到了右边约 35 个词，模型只看得到 8 个 token，所以这不是同等条件的比较。下表中，雪人题的 "feeling sad"、"I wish we didn't make the snowman" 和 Hop 题的 "he couldn't move" 都在模型可见范围之外；只看可见的 8 个 token，模型写"害怕"、写 "could" 并不算错。锚、skirt、种子三题所需的信息在可见范围内（锚在左边）。

| 题（右边开头） | 右边要求什么 | Claude 盲填 | 真实 | 1 个 epoch |
| --- | --- | --- | --- | --- |
| …knew what ⟦ ⟧ the boat stopped moving so much. | 船为什么不晃了？开头提过船有锚 | to do. He dropped the anchor and | to do. He dropped the anchor and | to do. Finally, the storm finally |
| …more and more noisy. ⟦ ⟧ jump off the monster's knee, but … he couldn't move. | 结尾要落在 "tried to"；Hop 害怕想逃 | Hop was very scared and he tried to | Hop was so scared that he tried to | Hop tried and tried, but he could |
| …Stripey and Bongo were ⟦ ⟧ the snowman. "I wish we didn't make the snowman. It was too hard." | 情绪是难过（后文 "feeling sad"），不是害怕 | very sad and upset as they looked at | sad because they worked so hard to make | scared. They quickly ran inside to call |
| …She was sad because ⟦ ⟧ skirt. | 结尾要落在修饰 skirt 的词上 | now there was mud all over her pretty | she didn't want to ruin her pretty | she couldn't wear her skirt anymore and |
| …She rubbed the ⟦ ⟧ in the ground. Every day, Lily watered the seed and waited for it to grow. | 种子必须种下去，还没长 | seed gently for luck and then planted it | dirt with her hands and put the seed | seed, then jewel it felt very smooth |

- 5 题都填通了，其中 2 题和原文几乎逐字一样（第 1 题完全一样）。
- 每一题都是从右往左想的：
  1. 先看右边第一个词，定下片段最后一两个词的语法形状（"tried to"、"and"、"her pretty"）；
  2. 再看右边后面二三十个词，推出片段里必须先交代什么（锚、难过而不是害怕、种子要种下去）；
  3. 有时还要从很远的左边找回一个东西（第 1 题的锚在 50 个词之前）；
  4. 最后才写开头，让它顺着左边，并且凑够正好 8 个 token。
- 模型的开头几乎总是对的（"to do."、"Hop"、"seed"）。在可见信息足够的题里，后面几步没做到：没想起锚，或者直接抽到垃圾词（"jewel"）。"could"、"害怕"两处之前算作模型的错，按可见范围看不成立（见上面的更正）。
- 这些都是"先想好结尾和内容、再动笔"的能力。大模型能在内部隐式完成这种向前规划；一个 725 万参数、每步只做一次前向的小模型，很可能就是做不到。

## 8. 我们目前的几种解释

1. **能力上限**：从右边的意思反推前面 8 个词该写什么，是语义上的规划。725 万参数的模型做得不好，靠训练量和规模才能改善（3.40 → 4.52 → 4.98）。如果是这样，在小模型上用 RL 压接合处，确实是死胡同；该做的是换更强的底座。
2. **奖励不对**：任何逐词 NLL 的奖励，奖励的都是接缝附近的局部通顺，所以 RL 主要改末尾几个词，有时把代价挪进片段内部。如果要奖励语义，需要语义评委，但 RLAIF 在原底座上要么被钻空子，要么和 RLVR 打平；在新底座上还没试。
3. **采样设置**：一部分断裂是温度 1 的尾部采样造成的，用 top-p 或更低的温度可能就会少很多。这一点还没测。
4. **结构本身**：后半段先写完、再也不改，前半段就是一个右侧固定的填空。只要这个结构不变，接合处就会存在；它的难度可能和"在中间填空"（FIM）一样，本来就比从左往右续写难，随规模下降，但不会消失。阶段 3 里加的块级潜变量 z，信息几乎都用在了跳跃词 slot 8 上，没有承担"这一块要写什么"的规划。

## 9. 我们缺的对照

- **同一个模型在没有右侧约束时写得怎么样。** 如果它自由写 8 个词，Haiku 也只给 4.5 分左右，那剩下的错就是模型整体水平，不是接合处特有的问题；如果自由写明显更好，接合处才是真问题。这个对照还没做。
- **采样设置**：同样的模型，改用 top-p 0.9 或温度 0.8 时的 Haiku 分。
- **噪声**：每个模型只有 50 条、一个种子；Haiku 的差距小于约 0.8 就分不出来。

## 10. 想请你回答的问题

1. 根据以上证据，继续用 RL（任何形式的奖励）去压接合处，是不是死胡同？
2. 接合处断裂是不是"右侧固定的填空"在小模型上的固有难度，会随规模自然消失？有没有相关的研究结论（FIM、插入式生成、双向规划等）可以参考？
3. 我们的测量（小评委多出的 NLL、Haiku 0–10 分、每个模型 50 条）是否足以支撑上面的结论？有没有明显的漏洞？
4. 如果只能再做一两个实验来判断方向，你会做什么？
5. 如果这个方向确实值得做下去，你会怎样让模型"从第一个词起就朝着右边去写"（例如规划 token、先写摘要再展开、允许回头修改后半段、换调度等）？

## 11. 第三方建议的两个实验：小规模结果（2026-11-06）

完整设置和数字见结果文档[第 27 节](three-level-step1-results/06-third-party-tests.md)；这里只列结论。都是小规模：实验 1 每格 20 个上下文，实验 2 只有 8 个上下文，单种子，评委是 Haiku（人工盲评的校准表已生成，还没填）。

**实验 1：采样方式与续写对照**（新抽的上下文；visible 视图 = 左文 + 片段 + 模型实际可见的 8 个 token；causal 续写只给左文）

| 条件 | 均分 | 合格（≥7） | 断开（≤3） |
| --- | ---: | ---: | ---: |
| 真实片段 | 7.75 | 90% | 0% |
| 同规模 causal 续写，原采样 / top-p 0.9 | 5.80 / 7.05 | 60% / 75% | 25% / 10% |
| 倒序底座填空，原采样 / top-p 0.9 | 4.75 / 6.20 | 35% / 60% | 35% / 15% |
| 倒序 + RLVR 填空，原采样 / top-p 0.9 | 5.75 / 5.90 | 50% / 40% | 15% / 20% |

1. **尾部采样是最大的单一因素**：底座改用 top-p 0.9，+1.45 ± 0.60；causal 续写也 +1.25。
2. **RLVR 的作用大约等于砍掉尾部**：原采样下 RLVR 比底座高 1.0；都用 top-p 0.9 时不再更好（−0.30 ± 0.51）。
3. **模型看不到的后文造成的扣分很小**：visible 比 full 只高 0.1–0.2。
4. **基础语言能力有差距**：同规模 causal 续写在 top-p 0.9 下也比真实低 0.70 ± 0.47。
5. **填空的额外负担约 0.85 ± 0.56 分**（top-p 0.9 下倒序填空 6.20 对 causal 续写 7.05）。

**实验 2：语义标准的 best-of-16**（底座，原采样，visible 视图）

- 随机一条合格的比例 25%；8 个上下文里，每个的 16 条中都至少有一条合格（合格条数 1–9）。
- 复核（另一个新的 Haiku 子代理）：按 Haiku 第一次打分选出的最好一条，从 8.38 掉到 6.38，复核合格 4/8；按强评委（512×8 causal）总 NLL 选出的，从 7.00 到 6.25，复核合格 5/8；随机一条 5.12，合格 2/8。
- 同一上下文的 16 条之内，强评委的总 NLL 与 Haiku 分的 Spearman 平均 −0.56（8 个上下文全部为负）。

**按你给的判断规则**："单条差、16 条里常有好答案"成立，下一步值得做筛选后的蒸馏或偏好训练，选择器可以直接用强评委的 NLL。我们还没有做。

**补充：top-p 0.8 + top-k 20**（同一批 20 个上下文；同批混入 top-p 0.9 的旧样本作锚点）

- 与 top-p 0.9 同批比较：+0.20 ± 0.32，基本一样。更紧的截断没有更好，偶尔还会和右边重复。
- RLVR 在这个设置下也没有额外收益（+0.00 ± 0.51）；填空比同规模续写低 1.00 ± 0.55。
- **方法上的发现**：同样 20 条 top-p 0.9 样本，换一批重新打分，平均低了 0.70 ± 0.24（排序一致，Spearman 0.85）。Haiku 不同批次之间有约 0.7 分的标尺偏移。上面第 6 节的模型比较是跨批次的，误差要按这个量级理解；实验 1 的条件混在同批里，不受影响。

**人工盲评校准（10 条）**：人均分 5.90，Haiku 6.30；Spearman 0.35；合格判断一致 7/10。人对"语法通但意思别扭"更严，Haiku 对少词这类表层语法更严。另外，数据里约 5.7% 的文档含 UTF-8 乱码（â€œ、â€™ 等），模型偶尔会采出这种碎片。

**top-p 0.9 下的逐槽 NLL（A1 测试）**：片段内部多出的 NLL 几乎清零（s43 评委下 slot 0–4 与真实相同），接合处只从 +1.84 降到 +1.57，凸起的相对高度反而更显眼。截断采样之后，剩下的主要问题就是接合处（右接缝）。按 NLL，RLVR 在 top-p 0.9 下仍让 slot 8 再降约 0.6；Haiku 在 20 条上分辨不出这个差别。

## 12. 续篇：逐词倒序（2026-11-06）

逐词倒序（g = 1）上的同一套测试，以及在它上面做的 RLVR 和 top-p 0.8，见 [token-reverse-briefing.md](token-reverse-briefing.md)。
