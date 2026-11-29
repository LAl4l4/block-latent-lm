"""RoPE 版论文主表的任务队列（给 colab/run_queue.py 用）。

- 5000 步 × seed 42–44，以及 1 epoch（219M tokens）× seed 42（Reverse / SkipFill 另加 seed 43）。
- 调度：Causal、SkipFill 及其只改写序版本、Reverse 及其只改写序版本、Forward（LCLM/LatLM 式）、
  7 词/步的 Reverse、Landing（PSF 式）、Forward。Delayed 已从论文中删掉，不跑。
- 样本评估：5k 和 1 epoch 的 seed 42 模型，评委是 RoPE 的 5k causal-s43；同时存下样本 id，
  以后换预训练评委（Qwen 等）对同一批样本重新打分。
- infill 测试（A1 接合处）：Reverse / SkipFill，top-p 1.0 和 0.9。
- 1 epoch 的任务排在前面，先占住并发槽。
"""

import os

SCHEDULES = {
    "causal": ["--schedule", "causal"],
    "reverse16g8": ["--schedule", "reverse", "--stagger", "16", "--segment", "8"],   # SkipFill，只改写序
    "reverse8g8": ["--schedule", "reverse", "--stagger", "8", "--segment", "8"],     # SkipFill
    "reverse16": ["--schedule", "reverse", "--stagger", "16"],                         # Reverse，只改写序
    "reverse8": ["--schedule", "reverse", "--stagger", "8"],                           # Reverse
    "forward8": ["--schedule", "forward", "--stagger", "8"],                           # Forward（LCLM/LatLM 式）
    "reverse0": ["--schedule", "reverse", "--stagger", "0"],                           # Reverse，7 词/步
    "landing": ["--schedule", "landing"],                                              # PSF 式前瞻
    "forward0": ["--schedule", "forward", "--stagger", "0"],                           # Forward，7 词/步
}
SEEDS_5K = (42, 43, 44)
EXTRA_1M = {"reverse8": (43,), "reverse8g8": (43,)}

# QUEUE_SMOKE=1：每组只训几十步、样本和 probe 只取少量，用来在本机走通整条流程。
SMOKE = bool(os.environ.get("QUEUE_SMOKE"))
SMOKE_TRAIN = ["--steps", "20", "--eval-every", "20", "--eval-windows", "64", "--warmup", "5"]


def jobs(work, data):
    global SCHEDULES, SEEDS_5K
    if SMOKE:
        SCHEDULES = {k: SCHEDULES[k] for k in ("causal", "reverse8g8", "reverse8")}
        SEEDS_5K = (42, 43)
    out = []
    root5, root1 = "rope-5k", "rope-1m"
    out.append({
        "name": "pytest",
        "args": ["-m", "pytest", "-q", "stage2/tests"],
        "stdout": "logs/pytest.txt",
        "outputs": ["logs/pytest.txt"],
        "copy": ["logs/pytest.txt"],
    })

    def train(root, arm, seed, extra, data_dir):
        if SMOKE:
            extra = SMOKE_TRAIN
        run = f"{arm}{'-ep1' if root == root1 and not SMOKE else ''}-s{seed}"
        name = f"{root}/{run}"
        out.append({
            "name": name,
            "args": ["-m", "stage2.mask.train", "--out", str(work / root), "--data", str(data / data_dir),
                     "--pos-emb", "rope", "--seed", str(seed), *SCHEDULES[arm], *extra],
            "outputs": [f"{root}/{run}/final.json", f"{root}/{run}/model.pt"],
            "copy": [f"{root}/{run}"],
            "clean": [f"{root}/{run}"],
            "deps": ["pytest"],
        })
        return name, run

    runs1 = {}
    for arm in SCHEDULES:
        for seed in (42, *EXTRA_1M.get(arm, ())):
            runs1[(arm, seed)] = train(root1, arm, seed, ["--epochs", "1"], "prepared-1m")
    runs5 = {}
    for seed in SEEDS_5K:
        for arm in SCHEDULES:
            runs5[(arm, seed)] = train(root5, arm, seed, [], "prepared")

    judge_name, _ = runs5[("causal", 43)]
    for root, runs, judge in ((root5, runs5, "causal-s43"), (root1, runs1, "../rope-5k/causal-s43")):
        s42 = [runs[(arm, 42)] for arm in SCHEDULES]
        result = f"{root}/sample-eval-s42-judge-s43.json"
        ids = f"{root}/samples-s42-judge-s43.pt"
        out.append({
            "name": f"{root}/samples",
            "args": ["-m", "stage2.mask.sample_eval", "--root", str(work / root),
                     "--runs", *[run for _, run in s42], "--judge", judge,
                     "--data", str(data / "prepared"), "--out", str(work / result),
                     "--save-ids", str(work / ids), *(["--prompts", "16"] if SMOKE else [])],
            "outputs": [result, ids],
            "copy": [result, ids],
            "deps": [name for name, _ in s42] + [judge_name],
        })
        for top_p in ("1.0", "0.9"):
            probe_runs = [(name, run) for (arm, seed), (name, run) in runs.items()
                          if arm in ("reverse8", "reverse8g8") and (seed == 42 or root == root1)]
            result = f"{root}/probe-p{top_p}.json"
            out.append({
                "name": f"{root}/probe-p{top_p}",
                "args": ["-m", "stage3.two_stream.rlvr", "probe",
                         "--runs", *[str(work / root / run) for _, run in probe_runs],
                         "--judges", str(work / root5 / "causal-s43"),
                         "--data", str(data / "prepared"), "--top-p", top_p,
                         "--out", str(work / result), *(["--windows", "16"] if SMOKE else [])],
                "outputs": [result],
                "copy": [result],
                "deps": [name for name, _ in probe_runs] + [judge_name],
            })
    # summarize 按 "<arm>-s<seed>" 配对 causal，只适用于 5k 目录（1 epoch 的目录名带 -ep1）。
    out.append({
        "name": f"{root5}/summary",
        "args": ["-m", "stage2.mask.summarize", str(work / root5)],
        "stdout": f"{root5}/summary.md",
        "outputs": [f"{root5}/summary.md"],
        "copy": [f"{root5}/summary.md"],
        "deps": [name for name, _ in runs5.values()],
    })

    # 1 epoch 的长任务先启动。
    order = {"pytest": 0}
    out.sort(key=lambda job: (order.get(job["name"], 1 if job["name"].startswith(root1 + "/")
                                         and "-ep1-" in job["name"] else 2)))
    return out
