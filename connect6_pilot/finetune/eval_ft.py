"""用與基礎模型測試相同的 40 題（seed 2026）評估微調後的模型。"""

import argparse
import json
import random
import sys
import time

from mlx_lm import generate, load

sys.path.insert(0, "../baseline")
import connect6 as c  # noqa: E402
from run_test import build_prompt  # noqa: E402
from fmt_list import build_prompt_list  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter-path")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=150)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fmt", default="grid")
    a = ap.parse_args()

    model, tok = load(a.model, adapter_path=a.adapter_path)
    rng = random.Random(2026)
    puzzles = [c.make_win_puzzle(rng) for _ in range(a.n)] + [c.make_block_puzzle(rng) for _ in range(a.n)]
    score = {"win": 0, "block": 0}
    illegal = 0
    with open(a.out, "w") as f:
        for i, pz in enumerate(puzzles):
            b, p = pz["board"], pz["player"]
            t = time.time()
            bp = build_prompt_list if a.fmt == "list" else build_prompt
            text = generate(model, tok, bp(b, p, 2, None, False), max_tokens=a.max_tokens)
            cells = c.parse_move(text)
            err = c.check_legal(b, cells, 2)
            check = c.win_solved if pz["type"] == "win" else c.block_solved
            ok = err is None and check(b, p, cells)
            score[pz["type"]] += ok
            illegal += err is not None
            row = {"id": i, "type": pz["type"], "move": [c.name(x) for x in cells], "illegal": err,
                   "solved": ok, "seconds": round(time.time() - t, 1), "output": text}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(i, pz["type"], row["move"], err or "", "SOLVED" if ok else "-", row["seconds"], "s", flush=True)
    print(f"win {score['win']}/{a.n}  block {score['block']}/{a.n}  illegal {illegal}/{2 * a.n}")


if __name__ == "__main__":
    main()
