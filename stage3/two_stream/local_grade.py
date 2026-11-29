"""用本地模型（llama.cpp 的 llama-server，OpenAI 兼容接口）给填空 / 续写条目打分，代替 Haiku 子代理。

评分标准与 stage3/two_stream/haiku_fill_prompt.md 相同（0–10 分 + 五个标记），但每条单独发一次请求：
条目之间互不影响，没有 Haiku 按批打分时的批次标尺漂移；温度 0，同一条重打结果不变。

输入是 fill_eval 写出的 v_XX / f_XX / b_XX … .jsonl，输出写到同目录的 <tag>_<文件名>.jsonl（默认 tag = qwen），
字段与 Haiku 的 scores_*.jsonl 相同；fill_eval analyze --judge qwen 读这些文件。已经打过分的 id 会跳过（可续跑）。

服务器（只用于打分，不能和训练同时占 GPU；--cache-ram 0 关掉默认 8 GB 的主机端提示缓存，否则已提交内存涨 13 GB）：
  cd E:\\App\\llama.cpp
  .\\llama-server.exe -m E:\\AppData\\lmmodels\\qwen\\qwen3.5-4b\\Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf ^
      -ngl 99 -c 16384 -np 4 --cache-ram 0 --jinja --host 127.0.0.1 --port 1234

用法（在仓库根目录）：
  python -m stage3.two_stream.local_grade --dir runs/llm-judge/fill --files v_00 v_01
"""


import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
import urllib.request

FLAGS = ("seam_before", "seam_after", "grammar", "reference", "logic")

RUBRIC = """You are a careful text-quality grader. The user gives one short children's-story excerpt. It may start or end mid-sentence; ignore that. Somewhere in it, a short span of about 6 words is marked like ⟦this⟧.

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

First quote the span and say in at most 15 words what is wrong with it (or "fine"), then give the flags, then the score.
Answer with one JSON object:
{"why": "...", "seam_before": false, "seam_after": false, "grammar": false, "reference": false, "logic": false, "score": 7}"""

SCHEMA = {
    "type": "object",
    "properties": {"why": {"type": "string", "maxLength": 300},
                   **{f: {"type": ["boolean", "null"]} for f in FLAGS},
                   "score": {"type": "integer", "minimum": 0, "maximum": 10}},
    "required": ["why", *FLAGS, "score"],
}


def ask(url, text, think, timeout=300):
    body = {"messages": [{"role": "system", "content": RUBRIC},
                         {"role": "user", "content": "Excerpt:\n" + text}],
            "temperature": 0.0, "max_tokens": 3000 if think else 400,
            "chat_template_kwargs": {"enable_thinking": think}}
    if not think:
        body["response_format"] = {"type": "json_schema", "json_schema": {"schema": SCHEMA}}
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.loads(response.read().decode("utf-8"))
    content = reply["choices"][0]["message"]["content"]
    found = re.findall(r"\{[^{}]*\}", content, re.S)
    if not found:
        raise ValueError(f"no JSON in reply: {content[:200]!r}")
    row = json.loads(found[-1])
    row["score"] = int(row["score"])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--files", nargs="+", required=True, help="条目文件名（不带 .jsonl），例如 v_00 f_01")
    p.add_argument("--tag", default="qwen", help="输出文件前缀：<tag>_<文件名>.jsonl")
    p.add_argument("--url", default="http://127.0.0.1:1234")
    p.add_argument("--think", action="store_true", help="打开思考模式（慢很多；不加 JSON 约束，从回复里取最后一个 JSON）")
    p.add_argument("--parallel", type=int, default=4, help="并发请求数，与服务器的 -np 一致")
    args = p.parse_args()
    for name in args.files:
        items = [json.loads(line) for line in (args.dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        out = args.dir / f"{args.tag}_{name}.jsonl"
        done = set()
        if out.exists():
            done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
        todo = [item for item in items if item["id"] not in done]
        start = time.time()

        def grade(item):
            for attempt in range(3):
                try:
                    return {"id": item["id"], **ask(args.url, item["text"], args.think)}
                except Exception as error:                     # 偶发的超时 / 格式错误：重试
                    last = error
                    time.sleep(1 + attempt)
            print(f"  {item['id']} failed: {last}")
            return None

        with ThreadPoolExecutor(args.parallel) as pool, open(out, "a", encoding="utf-8") as f:
            for row in pool.map(grade, todo):
                if row:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
        print(f"{name}: {len(todo)} graded, {len(done)} already done, {time.time() - start:.0f}s -> {out.name}")


if __name__ == "__main__":
    main()
