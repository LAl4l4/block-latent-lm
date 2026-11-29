"""queue_rope.py 与 queue_baselines.py 合成一个队列，配合 --workers 1 一次只跑一个任务。

L4 上实测（RoPE causal，5k 设置）：单任务 0.100 s/步；2 个并发各 0.25 s/步，3 个各 0.40 s/步，
7 个各约 0.93 s/步 —— 并发反而让总吞吐降 20–25%（CUDA MPS 更慢）。所以串行跑。
顺序：两个 pytest → 5k 的全部任务（主表、baseline、样本、Qwen 评委）→ 1 epoch 的全部任务，
这样 5k 的完整结果最先出来。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import queue_baselines  # noqa: E402
import queue_rope  # noqa: E402

FIRST = ("rope-5k/", "baselines-5k/", "lm-judge/5k")


def rank(job):
    if job["name"] in ("pytest", "baselines/pytest"):
        return 0
    return 1 if job["name"].startswith(FIRST) else 2


def jobs(work, data):
    return sorted(queue_rope.jobs(work, data) + queue_baselines.jobs(work, data), key=rank)
