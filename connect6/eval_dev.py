"""用開發題組（dev_v2）評估模型：調整資料或回答格式時，用這個分數來比較。

和 evaluate.py 的差別：題目直接讀檔案裡的提示詞（含對局局面），每一題依當時的
局面判斷著手對不對：
- 自己有威脅（win）：要連成六子。
- 對手有威脅（block）：要擋住所有威脅。
- 必勝手（force）：下完之後對手 2 子擋不完。
- 一般發展（quiet）：著手合法，而且沒有讓對手下一回合出現必勝手。這個標準很寬，
  比較兩個模型時主要看前三種。
回答如果先列出雙方的威脅（--answer scan 的格式），另外記錄那兩行寫得對不對。

執行（在 Project/ 內；需要約 16 GB 記憶體）：
    python -m connect6.eval_dev --adapter-path models/adapters/list_v2_400 \
        --out results/connect6/dev_list_v2_400.jsonl
"""

import argparse
import collections
import json
import os
import time

from .check_data import check_scan, position_kind
from .paths import DEV_SET, MODEL_4BIT
from .prompts import parse_prompt
from .puzzles import block_solved, win_solved
from .rules import check_legal, name, other, parse_move
from .search import forcing_moves, is_forcing


def safe(board, p, cells):
    """p 下了 cells 之後，對手下一回合沒有必勝手。"""
    b = board.copy()
    for x in cells:
        b.put(x, p)
    return not forcing_moves(b, other(p), first=True)


JUDGE = {
    "first": lambda board, p, cells: True,
    "win": win_solved,
    "block": block_solved,
    "force": is_forcing,
    "quiet": safe,
}


def judge(row, reply):
    """評一題，回傳（著手, 違規原因或 None, 是否正確, 威脅列表是否正確或 None）。"""
    board, p, need = parse_prompt(row["prompt"])
    cells = parse_move(reply)
    err = check_legal(board, cells, need)
    kind = position_kind(board, p, need, row["kind"])
    ok = err is None and JUDGE[kind](board, p, cells)
    head = reply.rpartition("理由：")[0]
    scan_ok = check_scan(board, p, head) is None if head.strip() else None
    return cells, err, ok, scan_ok


def summarize(rows):
    """各題型（對局局面再依著手種類細分）的正確題數。"""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["type"] if r["type"] != "play" else f"play-{r['kind']}"].append(r)
    parts = [f"{g} {sum(r['solved'] for r in rs)}/{len(rs)}" for g, rs in groups.items()]
    tactic = [r for r in rows if r["kind"] != "quiet"]
    illegal = sum(r["illegal"] is not None for r in rows)
    line = f"{'  '.join(parts)}\ntactical {sum(r['solved'] for r in tactic)}/{len(tactic)}"
    line += f"  all {sum(r['solved'] for r in rows)}/{len(rows)}  illegal {illegal}/{len(rows)}"
    scans = [r["scan_ok"] for r in rows if r["scan_ok"] is not None]
    if scans:
        line += f"  scan correct {sum(scans)}/{len(scans)}"
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_4BIT)
    ap.add_argument("--adapter-path", help="微調後的 adapter 資料夾；不給就評估未微調的模型")
    ap.add_argument("--data", default=DEV_SET)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--out", required=True, help="每題結果的輸出檔（.jsonl）")
    a = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import generate, load

    print("settings:", json.dumps(vars(a), ensure_ascii=False), flush=True)
    with open(a.data) as f:
        data = [json.loads(line) for line in f]
    model, tok = load(a.model, adapter_path=a.adapter_path)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows = []
    t0 = time.time()
    with open(a.out, "w") as f:
        for d in data:
            t = time.time()
            reply = generate(model, tok, d["prompt"], max_tokens=a.max_tokens)
            cells, err, ok, scan_ok = judge(d, reply)
            row = {
                "id": d["id"],
                "type": d["type"],
                "kind": d["kind"],
                "move": [name(x) for x in cells],
                "illegal": err,
                "solved": ok,
                "scan_ok": scan_ok,
                "seconds": round(time.time() - t, 1),
                "output": reply,
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            mark = "SOLVED" if ok else "-"
            print(f"{row['id']} {row['type']} {row['kind']} {row['move']} {err or ''} {mark}")

    print(summarize(rows))
    print(f"total {time.time() - t0:.0f} s, peak memory {mx.get_peak_memory() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
