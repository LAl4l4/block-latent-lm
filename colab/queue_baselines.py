"""外部 baseline（MTP、BD3-LM）与 Qwen 评委的任务队列（给 colab/run_queue.py 用），可与 queue_rope.py 同时跑。

- MTP：K=2 和 K=7 两个模型（2 词/步与 7 词/步各用自己的头数），另报自推测解码（无损）。
- BD3-LM：块长 16，每块 T ∈ {16, 8, 4, 2} 步去噪（1、2、4、8 词/步），随机或按置信度揭开。
- 5000 步 × seed 42–44；1 epoch × seed 42（先等同一模型 5k 的 seed 42 跑完并通过数值检查）。
- 样本评委与主队列相同（RoPE 5k causal-s43，来自主队列）；样本 id 存下来给 Qwen3-0.6B-Base 再打分。
- Qwen 评委对主队列和本队列的全部样本打分（同一批 prompt、同一采样种子）。
"""

import os

MODELS = {
    "mtp2": ["--model", "mtp", "--predict", "2"],
    "mtp7": ["--model", "mtp", "--predict", "7"],
    "bd3": ["--model", "bd3"],
}
CHECK = {"mtp2": ("steady_ce", 2.6), "mtp7": ("steady_ce", 2.6), "bd3": ("steady_nelbo", 4.0)}
SEEDS_5K = (42, 43, 44)
QWEN = "Qwen/Qwen3-0.6B-Base"

SMOKE = bool(os.environ.get("QUEUE_SMOKE"))
SMOKE_TRAIN = ["--steps", "20", "--eval-every", "20", "--eval-windows", "64", "--warmup", "5",
               "--batch-size", "16"]


def jobs(work, data):
    global SEEDS_5K, CHECK
    if SMOKE:
        SEEDS_5K = (42,)
        CHECK = {k: (key, 1e9) for k, (key, _) in CHECK.items()}
    root5, root1 = "baselines-5k", "baselines-1m"
    out = [{
        "name": "baselines/pytest",
        "args": ["-m", "pytest", "-q", "stage2/tests"],
        "stdout": "logs/pytest-baselines.txt",
        "outputs": ["logs/pytest-baselines.txt"],
        "copy": ["logs/pytest-baselines.txt"],
    }]

    def train(root, model, seed, extra, data_dir, deps):
        run = f"{model}{'-ep1' if root == root1 and not SMOKE else ''}-s{seed}"
        name = f"{root}/{run}"
        out.append({
            "name": name,
            "args": ["-m", "stage2.baselines.train", "--out", str(work / root), "--data", str(data / data_dir),
                     "--seed", str(seed), *MODELS[model], *(SMOKE_TRAIN if SMOKE else extra)],
            "outputs": [f"{root}/{run}/final.json", f"{root}/{run}/model.pt"],
            "copy": [f"{root}/{run}"],
            "clean": [f"{root}/{run}"],
            "deps": deps,
        })
        return name, run

    runs5, runs1 = {}, {}
    for seed in SEEDS_5K:
        for model in MODELS:
            runs5[(model, seed)] = train(root5, model, seed, [], "prepared", ["baselines/pytest"])
    for model in MODELS:
        name5, run5 = runs5[(model, 42)]
        key, limit = CHECK[model]
        check = f"{root5}/{run5}/check"
        out.append({
            "name": check,
            "args": ["colab/check_final.py", str(work / root5 / run5), key, str(limit)],
            "outputs": [f"{root5}/{run5}/check-{key}.ok"],
            "copy": [f"{root5}/{run5}/check-{key}.ok"],
            "deps": [name5],
        })
        runs1[(model, 42)] = train(root1, model, 42, ["--epochs", "1"], "prepared-1m", [check])

    judge = {"job": "rope-5k/causal-s43", "copy": ["rope-5k/causal-s43"]}
    sample_files = {}
    for root, runs in ((root5, runs5), (root1, runs1)):
        chosen = [runs[(model, 42)] for model in MODELS]
        result, ids = f"{root}/sample-eval-s42-judge-s43.json", f"{root}/samples-s42-judge-s43.pt"
        out.append({
            "name": f"{root}/samples",
            "args": ["-m", "stage2.baselines.sample_eval", "--root", str(work / root),
                     "--runs", *[run for _, run in chosen], "--judge", str(work / "rope-5k" / "causal-s43"),
                     "--data", str(data / "prepared"), "--out", str(work / result), "--save-ids", str(work / ids),
                     *(["--prompts", "8", "--bd3-steps", "4", "2"] if SMOKE else [])],
            "outputs": [result, ids],
            "copy": [result, ids],
            "deps": [name for name, _ in chosen],
            "requires": [judge],
        })
        sample_files[root] = (f"{root}/samples", ids)

    # Qwen 评委：主队列的样本（requires）+ 本队列的样本（deps），5k 和 1 epoch 各一个任务。
    for tag, main_root, base_root in (("5k", "rope-5k", root5), ("1m", "rope-1m", root1)):
        main_ids = f"{main_root}/samples-s42-judge-s43.pt"
        base_job, base_ids = sample_files[base_root]
        result = f"lm-judge/qwen3-0.6b-base-{tag}.json"
        out.append({
            "name": f"lm-judge/{tag}",
            "args": ["-m", "stage2.baselines.lm_judge", "--samples", str(work / main_ids), str(work / base_ids),
                     "--tokenizer", str(data / "prepared" / "tokenizer.json"), "--model", QWEN,
                     "--out", str(work / result)],
            "outputs": [result],
            "copy": [result],
            "deps": [base_job],
            "requires": [{"job": f"{main_root}/samples", "copy": [main_ids]}],
        })
    return out
