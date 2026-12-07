#!/usr/bin/env python3
"""把 HF / ModelScope 上 openai/gsm8k 的 parquet 文件转成 gsm8k.py 要的 gsm8k.json（JSON 列表，每项 {"question", "answer"}）。

    python3 gsm8k_from_hf.py -o gsm8k.json test-00000-of-00001.parquet

文件来源（二选一，下 main 配置的 test 这一个文件）：
  HF        https://huggingface.co/datasets/openai/gsm8k/tree/main/main
  ModelScope https://www.modelscope.cn/datasets/AI-ModelScope/gsm8k
要装 pyarrow（镜像里自带，可以在容器里跑）。不排序、不去重、不改内容，行数应当是 1319。
"""
import argparse
import json

import pyarrow.parquet as pq

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("parquet", nargs="+")
ap.add_argument("-o", "--out", default="gsm8k.json")
a = ap.parse_args()
rows = []
for p in a.parquet:
    t = pq.read_table(p)
    names = t.column_names
    assert {"question", "answer"} <= set(names), "%s 的列是 %s，不是 gsm8k 的 main 配置" % (p, names)
    rows += [{"question": q, "answer": r} for q, r in zip(t.column("question").to_pylist(), t.column("answer").to_pylist())]
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False)
print("%d 题 -> %s" % (len(rows), a.out))
