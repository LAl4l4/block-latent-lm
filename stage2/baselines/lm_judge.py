"""用预训练语言模型（默认 Qwen3-0.6B-Base）给已存下的样本打分。

输入是 sample_eval --save-ids 存下的 .pt（样本 token id，含真实文本参照）。每条样本先用我们的分词器解码成文字，
再用评委自己的分词器重新切词，算每个评委词的 −log p（条件是它左边的全部文字，包括 prompt）。
为了保留逐 slot / 接缝处的分析，把每个评委词的 NLL 按字符位置归到"它最后一个字符所在的那个我们的词"上，
于是得到每个我们的词的 NLL（nat/我们的词），和自家评委的指标同一口径：
  judge_ce / judge_steady_ce / judge_steady_first_ce / judge_steady_by_slot
另外报告 Gen PPL（按评委词平均后取指数，扩散模型论文的常用口径）、每字符 NLL、
样本内 unigram 熵（低熵 = 单调重复，Gen PPL 会因此偏低）和重复 4-gram 比例。

  python -m stage2.baselines.lm_judge --samples runs/rope-5k/samples-s42-judge-s43.pt ... \
      --tokenizer data/prepared/tokenizer.json --out runs/lm-judge/qwen3-0.6b.json
"""

import argparse
import bisect
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from stage2.mask.sample_eval import repeated_4grams


def char_ends(tokenizer, ids):
    """我们的第 i 个词在解码文字中的结束字符位置（前缀解码，单调不减）。"""
    ends, best = [], 0
    for i in range(1, len(ids) + 1):
        best = max(best, len(tokenizer.decode(ids[:i])))
        ends.append(best)
    return ends


def assign(ends, spans, nlls, prompt_chars, count):
    """把评委词的 NLL 归到我们的词上。spans[j] = 评委词 j 的 (起, 止) 字符位置。

    返回长度 count 的列表（只含生成部分）：评委词最后一个字符落在哪个我们的词里，就记到那个词上；
    最后一个字符还在 prompt 里的评委词不计。"""
    out = [0.0] * count
    first = len(ends) - count
    for (start, stop), nll in zip(spans, nlls):
        if stop <= prompt_chars or stop <= start:
            continue
        i = bisect.bisect_left(ends, stop)        # 第一个结束位置 ≥ stop 的词
        i = min(i, len(ends) - 1)
        if i >= first:
            out[i - first] += nll
    return out


def unigram_entropy(row):
    counts = {}
    for t in row:
        counts[t] = counts.get(t, 0) + 1
    n = len(row)
    return -sum(c / n * math.log(c / n) for c in counts.values())


@torch.inference_mode()
def score_texts(model, lm_tok, texts, device, batch_size):
    """返回每条文字的 [(start, stop)]、[nll]（第一个评委词没有条件，不给分）。"""
    out = []
    for i in range(0, len(texts), batch_size):
        enc = lm_tok(texts[i : i + batch_size], return_offsets_mapping=True, return_tensors="pt",
                     padding=True, add_special_tokens=False)
        ids = enc["input_ids"].to(device)
        att = enc["attention_mask"].to(device)
        logits = model(input_ids=ids, attention_mask=att).logits.float()
        logp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
        for row in range(ids.shape[0]):
            n = int(att[row].sum())
            offsets = enc["offset_mapping"][row][1:n].tolist()
            out.append(([tuple(o) for o in offsets], (-logp[row, : n - 1]).tolist()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=Path, nargs="+", required=True)
    p.add_argument("--tokenizer", type=Path, default=Path("data/prepared/tokenizer.json"))
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    ours = Tokenizer.from_file(str(args.tokenizer))
    lm_tok = AutoTokenizer.from_pretrained(args.model)
    lm_tok.padding_side = "right"
    if lm_tok.pad_token is None:
        lm_tok.pad_token = lm_tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device).eval()

    results = {"judge": args.model}
    for path in args.samples:
        data = torch.load(path)
        prompt, blocks, size = data["prompt"], data["blocks"], data["block_size"]
        gen = blocks * size
        for label, ids in data["ids"].items():
            rows = ids.long().tolist()
            texts, ends_all, prompt_chars = [], [], []
            for row in rows:
                ends = char_ends(ours, row)
                texts.append(ours.decode(row))
                ends_all.append(ends)
                prompt_chars.append(ends[prompt - 1])
            scored = score_texts(model, lm_tok, texts, device, args.batch_size)
            per_token, lm_nll, lm_count, chars = [], 0.0, 0, 0
            for (spans, nlls), ends, pc, text in zip(scored, ends_all, prompt_chars, texts):
                per_token.append(assign(ends, spans, nlls, pc, gen))
                for (start, stop), nll in zip(spans, nlls):
                    if stop > pc and stop > start:
                        lm_nll += nll
                        lm_count += 1
                chars += len(text) - pc
            nll = torch.tensor(per_token).view(len(rows), blocks, size)
            steady = nll[:, 2:]
            key = f"{path.parent.name}/{path.stem}:{label}"
            results[key] = {
                "judge_ce": float(nll.mean()),
                "judge_steady_ce": float(steady.mean()),
                "judge_steady_first_ce": float(steady[:, :, 0].mean()),
                "judge_steady_by_slot": steady.mean((0, 1)).tolist(),
                "gen_ppl": math.exp(lm_nll / max(1, lm_count)),
                "nll_per_char": lm_nll / max(1, chars),
                "unigram_entropy": sum(unigram_entropy(r[prompt:]) for r in rows) / len(rows),
                "repeated_4gram": repeated_4grams(ids[:, prompt:].long()),
                "samples": len(rows),
            }
            print(key, json.dumps({k: v for k, v in results[key].items() if k != "judge_steady_by_slot"}),
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
