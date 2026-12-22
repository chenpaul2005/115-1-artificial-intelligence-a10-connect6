"""產生六子棋戰術題的監督式微調資料（題目與正解都由規則程式自動產生）。"""

import json
import random
import sys

sys.path.insert(0, "../baseline")
import connect6 as c  # noqa: E402
from run_test import build_prompt  # noqa: E402
from fmt_list import build_prompt_list  # noqa: E402

DIR_NAME = {(1, 0): "直線", (0, 1): "橫線", (1, 1): "右上斜線", (1, -1): "左上斜線"}


def direction(w):
    return DIR_NAME[(w[1][0] - w[0][0], w[1][1] - w[0][1])]


def label(pz):
    b, p = pz["board"], pz["player"]
    if pz["type"] == "win":
        w = b.threats(p)[0]
        gaps = [x for x in w if b.get(x) == c.EMPTY]
        stones = "、".join(c.name(x) for x in w if b.get(x) == p)
        reason = f"我方在{direction(w)}上已有四子（{stones}），補上 {c.name(gaps[0])}、{c.name(gaps[1])} 連成六子獲勝。"
        move = gaps
    else:
        q = c.other(p)
        w = b.threats(q)[0]
        cand = sorted({x for t in b.threats(q) for x in t if b.get(x) == c.EMPTY})
        move = next([a, d] for i, a in enumerate(cand) for d in cand[i + 1 :] if c.block_solved(b, p, [a, d]))
        stones = "、".join(c.name(x) for x in w if b.get(x) == q)
        reason = (f"對手在{direction(w)}上已有四子（{stones}），擋在 {c.name(move[0])}、{c.name(move[1])}，"
                  "對手就無法連成六子。")
    return f"理由：{reason}\n落子：{c.name(move[0])} {c.name(move[1])}"


def make(n, seed, fmt):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        pz = c.make_win_puzzle(rng) if i % 2 == 0 else c.make_block_puzzle(rng)
        bp = build_prompt_list if fmt == "list" else build_prompt
        prompt = bp(pz["board"], pz["player"], 2, None, think=False)
        rows.append({"prompt": prompt, "completion": label(pz) + "<|im_end|>"})
    return rows


if __name__ == "__main__":
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    fmt = sys.argv[2] if len(sys.argv) > 2 else "grid"
    out = "data" if fmt == "grid" else f"data_{fmt}"
    import os
    os.makedirs(out, exist_ok=True)
    for name, n, seed in [("train", n_train, 1), ("valid", 40, 2)]:  # 測試題用 seed 2026，不重疊
        with open(f"{out}/{name}.jsonl", "w") as f:
            for r in make(n, seed, fmt):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(open(f"{out}/train.jsonl").readline()[-500:])
