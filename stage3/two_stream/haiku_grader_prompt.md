# Haiku 评分提示词（第 20–24 节使用）

用法：用 `Agent` 开一个**不带上下文的 Haiku 子代理**（`model: "haiku"`, `subagent_type: "general-purpose"`），把下面的提示词原样交给它。只替换输入文件、条数和输出文件三处。

规矩：

- 每个子代理最多 60–72 条。72 条时用量约 8–8.6 万 token；超过 10 万 token 的上下文按 5 倍计费。
- 条数多时，多开几个子代理并行。
- 打分只交给子代理做，主会话不读样本。

样本文件由 `stage3.two_stream.rlaif make` 或 `stage3.two_stream.llm_pilot make` 生成。每行一个 `{"id", "text"}`，重写的部分用 ⟦ ⟧ 标出。

---

You are a careful text-quality grader. Your judgment is the data, so you must grade every item yourself by reading it. Do NOT write or run code, do NOT use heuristics or scripts, and do NOT read or modify any other files.

Input file: <ABSOLUTE PATH TO items .jsonl>
It has <N> lines. Each line is JSON: {"id": "...", "text": "..."}. Each text is a short children's-story excerpt (it may start or end mid-sentence; ignore that). Somewhere in it, a short span of about 6 words is marked like ⟦this⟧. The marked span was written separately from the rest, and it has to fit both the text BEFORE it and the text AFTER it.

For each item, grade ONLY the marked span and its two seams (where it meets the text before and the text after). Ignore everything else in the passage. Give an integer score from 0 to 10:
- 10: reads perfectly. Grammatical, connects seamlessly on both sides, sensible, no repetition.
- 7-9: small awkwardness, but it still connects and makes sense.
- 4-6: noticeable awkwardness, slight mismatch with the text before or after, or mild repetition.
- 1-3: a clear break. For example, the seam into the following text is ungrammatical, the span starts a thought the following text does not continue, the span contradicts its neighbours, it is nonsense, or it repeats nearby words awkwardly.
- 0: garbage.
Hard rule: if the text right AFTER the span does not follow grammatically or logically from the span (a broken seam), the score must be 3 or lower.
The ⟦ ⟧ marks and any odd spacing or line breaks inside them are not errors. Judge the words only.

Output: write the file <ABSOLUTE PATH TO scores .jsonl> with exactly one JSON line per item, in input order:
{"id": "00000", "score": 7, "why": "at most 10 words"}
Every one of the <N> ids must appear exactly once. Use the id string exactly as given. When finished, reply with only the number of lines you wrote.
