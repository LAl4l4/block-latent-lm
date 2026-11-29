"""打包上传到 Google Drive 的文件夹：代码 zip、本机数据的参考哈希、tokenizer、Colab notebook。

  python colab/pack.py            # 输出到 tmp/colab-upload/BPLM-colab/
把输出文件夹整个拖进 Google Drive 的 MyDrive/，然后在 Colab 里打开其中的 rope_main.ipynb。
数据不上传：notebook 在 Colab 上重新下载 TinyStories（按 data_prep/source.json 校验 SHA-256），
用同一个 tokenizer 重新生成，再和这里带上的本机 metadata 逐个核对 token 哈希。
"""

import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp" / "colab-upload" / "BPLM-colab"
CODE_DIRS = ("colab", "common", "data_prep", "stage2", "stage3")
CODE_FILES = ("requirements.txt", "pytest.ini")
SKIP_PARTS = {"__pycache__", ".pytest_cache"}

DRIVE = "/content/drive/MyDrive/colab-upload/BPLM-colab"   # 实际上传后的位置


def code_zip(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE_FILES:
            z.write(ROOT / name, name)
        for top in CODE_DIRS:
            for file in sorted((ROOT / top).rglob("*")):
                rel = file.relative_to(ROOT)
                if file.is_file() and not SKIP_PARTS & set(rel.parts) and file.suffix not in (".pyc", ".pt"):
                    z.write(file, rel.as_posix())


def cell(kind, text):
    lines = text.strip("\n").splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def notebook():
    cells = [
        cell("markdown", """
# BlockParallelLM：RoPE 主表重跑

按顺序运行全部单元。队列可续跑：断线后重新连接、从头再运行一遍即可，已完成的任务会跳过。
结果在 Drive 的 `MyDrive/colab-upload/BPLM-colab/work/`，进度在 `work/status.txt`。
"""),
        cell("code", """
!nvidia-smi
import torch
print(torch.__version__, torch.cuda.get_device_name(0), "bf16:", torch.cuda.is_bf16_supported())
"""),
        cell("code", """
from google.colab import drive
drive.mount('/content/drive')
"""),
        cell("code", f"""
import os, shutil, zipfile
BASE = '{DRIVE}'
CODE = '/content/BlockParallelLM'
DATA = '/content/data'
if os.path.exists(CODE):
    shutil.rmtree(CODE)
zipfile.ZipFile(f'{{BASE}}/code.zip').extractall(CODE)
os.chdir(CODE)
!pip -q install tokenizers==0.23.3
"""),
        cell("code", """
# 重新生成数据（/content 每次换运行时都会清空）；约几分钟。
if not os.path.exists(f'{DATA}/prepared-1m/metadata.json'):
    os.makedirs(f'{DATA}/raw', exist_ok=True)
    shutil.copy(f'{CODE}/data_prep/source.json', f'{DATA}/raw/source.json')
    !python -m data_prep.download --output {DATA}/raw
    !python -m data_prep.prepare --raw {DATA}/raw --output {DATA}/prepared --tokenizer {BASE}/ref/tokenizer.json
    !python -m data_prep.prepare --raw {DATA}/raw --output {DATA}/prepared-1m --train-count 1000000 --tokenizer {BASE}/ref/tokenizer.json
"""),
        cell("code", """
# 和本机数据逐个核对哈希；不一致就停下，不要开跑。
import json
for name in ('prepared', 'prepared-1m'):
    ref = json.load(open(f'{BASE}/ref/{name}-metadata.json'))
    got = json.load(open(f'{DATA}/{name}/metadata.json'))
    assert ref['tokenizer_sha256'] == got['tokenizer_sha256'], (name, 'tokenizer')
    for split in ('train', 'dev'):
        a, b = ref['splits'][split]['tokens_sha256'], got['splits'][split]['tokens_sha256']
        assert a == b, (name, split, a, b)
print('数据与本机一致')
"""),
        cell("code", """
# 队列在后台运行（不占住这个单元），日志写到 /content/queue_*.log，进度写到 Drive 的 work/status*.txt。
import subprocess, sys
def start_queue(code_dir, queue, workers, status, log):
    cmd = [sys.executable, f'{code_dir}/colab/run_queue.py', '--queue', f'{code_dir}/colab/{queue}',
           '--work', '/content/work', '--data', DATA, '--mirror', f'{BASE}/work',
           '--workers', str(workers), '--status', status]
    return subprocess.Popen(cmd, cwd=code_dir, stdout=open(f'/content/{log}', 'a'),
                            stderr=subprocess.STDOUT, start_new_session=True)

# 主表 + baseline + Qwen 评委合成一个队列（colab/queue_all.py，66 个任务），一次只跑一个：L4 上并发或 MPS 都更慢。
main_queue = start_queue(CODE, 'queue_all.py', 1, 'status.txt', 'queue_rope.log')
"""),
        cell("code", """
# 第二个队列已并进上一格的 queue_all.py（baseline、样本、Qwen 评委都在里面）；这里只装 Qwen 评委要的 transformers。
!pip -q install "transformers>=4.51"
"""),
        cell("code", """
# 进度监视（串行队列 queue_all.py）：每 2 分钟刷新；中断这个单元不影响后台队列。
import time, glob
from IPython.display import clear_output
while True:
    clear_output(wait=True); print(open(f'{BASE}/work/status.txt').read()); print(''.join(open('/content/queue_rope.log').readlines()[-4:]))
    for f in sorted(glob.glob('/content/work/*/*/metrics.jsonl'), key=os.path.getmtime)[-1:]: print(f.split('/')[-2], open(f).readlines()[-1][:170])
    time.sleep(120)
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "ref").mkdir(parents=True)
    code_zip(OUT / "code.zip")
    shutil.copy(ROOT / "data" / "prepared" / "tokenizer.json", OUT / "ref" / "tokenizer.json")
    for name in ("prepared", "prepared-1m"):
        shutil.copy(ROOT / "data" / name / "metadata.json", OUT / "ref" / f"{name}-metadata.json")
    (OUT / "rope_main.ipynb").write_text(json.dumps(notebook(), ensure_ascii=False, indent=1), encoding="utf-8")
    for file in sorted(OUT.rglob("*")):
        if file.is_file():
            print(f"{file.stat().st_size / 1e6:8.2f} MB  {file.relative_to(OUT.parent)}")


if __name__ == "__main__":
    main()
