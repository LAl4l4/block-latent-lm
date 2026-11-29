"""门控：final.json 里某个指标必须是有限数且低于上限，否则退出码 1（依赖它的长任务就不会启动）。

  python colab/check_final.py RUN_DIR KEY MAX
"""

import json
import math
from pathlib import Path
import sys

run, key, limit = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
value = json.loads((run / "final.json").read_text(encoding="utf-8"))[key]
print(f"{run.name} {key} = {value} (上限 {limit})")
if not (math.isfinite(value) and value < limit):
    sys.exit(1)
(run / f"check-{key}.ok").write_text(str(value), encoding="utf-8")
