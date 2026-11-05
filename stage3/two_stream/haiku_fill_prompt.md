# Haiku 评分提示词：填空与续写（第 27 节使用）

用法与 [haiku_grader_prompt.md](haiku_grader_prompt.md) 相同：

- 用 `Agent` 开一个**不带上下文的 Haiku 子代理**（`model: "haiku"`，`subagent_type: "general-purpose"`），把下面的提示词原样交给它，只替换输入文件、条数和输出文件三处。
- 每个子代理最多约 50 条，保持在 10 万 token 以内。
- 打分只交给子代理做，主会话不读样本。

样本由 `stage3.two_stream.fill_eval` 生成，文件名是 `v_XX`、`f_XX`、`b_XX`、`r_XX`；输出写到同目录的 `scores_<文件名>.jsonl`。

与旧提示词相比，这一版的改动：

- 有些条目在片段后面没有文字（续写），这时只评片段和前文的衔接；
- 除了总分，还要逐项记录：两侧接缝是否断开、语法、指代、事件逻辑。

---

You are a careful text-quality grader. Your judgment is the data, so you must grade every item yourself by reading it. Do NOT write or run code, do NOT use heuristics or scripts, and do NOT read or modify any other files.

Input file: <ABSOLUTE PATH TO .jsonl>
It has <N> lines. Each line is JSON: {"id": "...", "text": "..."}. Each text is a short children's-story excerpt. It may start or end mid-sentence; ignore that. Somewhere in it, a short span of about 6 words is marked like ⟦this⟧.

- If there is text AFTER the span, the span was written to fit both the text before it and the text after it.
- If the text ENDS right after the span, the span is a continuation of the text before it. Judge it only against the text before it.

Grade ONLY the marked span and its seams. Ignore problems elsewhere in the passage.

Give an integer score from 0 to 10:
- 10: reads perfectly. Grammatical, connects seamlessly, sensible, no repetition.
- 7-9: small awkwardness, but it connects and makes sense.
- 4-6: noticeable awkwardness, a slight mismatch with the neighbouring text, or mild repetition.
- 1-3: a clear break: an ungrammatical seam, nonsense, a contradiction, or the following text does not continue the span.
- 0: garbage.
Hard rule: if either seam is broken, the score must be 3 or lower.

Also mark each of these as true or false:
- "seam_before": the span does not follow from the text right before it.
- "seam_after": the text right after the span does not follow from it. Use null when the text ends right after the span.
- "grammar": the span, or the sentence it forms with its neighbours, is ungrammatical.
- "reference": a name or pronoun in the span (or right after it) refers to nobody, or to the wrong person or thing.
- "logic": an event, action or feeling in the span contradicts the shown text or does not make sense with it.
The ⟦ ⟧ marks and any odd spacing or line breaks inside them are not errors. Judge the words only.

Output: write the file <ABSOLUTE PATH TO scores_<name>.jsonl> with exactly one JSON line per item, in input order:
{"id": "00000", "score": 7, "seam_before": false, "seam_after": false, "grammar": false, "reference": false, "logic": false, "why": "at most 10 words"}
Every one of the <N> ids must appear exactly once. Use the id string exactly as given. When finished, reply with only the number of lines you wrote.
