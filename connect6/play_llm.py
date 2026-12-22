"""語言模型對程式對手的完整對局。

把語言模型包成 play.py 的 player 函式，和 random、heuristic、search 三種程式對局，
記錄勝負、違規著手與每一手的時間。

模型的回答違規時（座標數量不對、重複、下在已有棋子的點）有兩種處理方式：
- 嚴格：違規的一方直接判負（play.py 原本的規則）。
- 寬鬆：保留回答中合法的子，缺的子由啟發式程式補下，棋局繼續。
這裡下的是寬鬆的棋局。同一盤棋在第一次違規之前，兩種方式的過程完全相同，所以
嚴格的結果可以直接推出來：有違規的那一盤算負，其他不變。

執行（在 Project/ 內；需要約 16 GB 記憶體）：
    python -m connect6.play_llm --adapter-path models/adapters/list_v2scan_10000 \
        --games 40 --out results/connect6/games_list_v2scan_10000.jsonl
每下完一盤就寫進輸出檔；中斷後用同一個指令重跑，會跳過已經下完的棋局。
"""

import argparse
import json
import os
import random
import time

from .bots import bot_move
from .paths import MODEL_4BIT
from .play import PLAYERS, play_game
from .prompts import build_prompt_list
from .puzzles import block_solved, win_solved
from .rules import BLACK, WHITE, check_legal, name, other, parse_move

OPPONENTS = ("random", "heuristic", "search")


def repair(board, p, need, cells, rng):
    """違規的回答：保留其中合法的子，缺的子由啟發式程式補下。"""
    b = board.copy()
    keep = []
    for x in cells:
        if len(keep) < need and check_legal(b, [x], 1) is None:
            keep.append(x)
            b.put(x, p)
    if len(keep) < need:
        keep += bot_move(b, p, need - len(keep), rng)
    return keep


def situation(board, p):
    """這一手的局面：win（自己能直接獲勝）、block（必須防守）或 other。"""
    if board.threats(p):
        return "win"
    if board.threats(other(p)):
        return "block"
    return "other"


def prompt_for_adapter(path: str | None):
    """依 V4 與 V4.1 的資料夾名稱選用訓練格式，其他模型用原本的座標清單。"""
    from . import directional, make_v42, occupancy
    from .make_v5 import MODEL as V5_MODEL

    if path and os.path.basename(os.path.normpath(path)) == V5_MODEL:
        return make_v42.build_prompt

    for version in (directional, occupancy, make_v42):
        if path and os.path.basename(os.path.normpath(path)) == version.MODEL:
            return version.build_prompt
    return build_prompt_list


def make_llm_player(model, tok, log, max_tokens=300, lenient=True, prompt_fn=build_prompt_list):
    """把語言模型包成 player 函式；每一手的細節加進 log（一個 list）。

    lenient=False 時違規的回答原樣回傳，由 play_game 判負。
    """
    from mlx_lm import generate  # 延後載入：只用程式對手時不需要 mlx

    def player(board, p, need, last, rng):
        t = time.time()
        prompt = prompt_fn(board, p, need, last)
        text = generate(model, tok, prompt, max_tokens=max_tokens)
        cells = parse_move(text)
        err = check_legal(board, cells, need)
        played = repair(board, p, need, cells, rng) if err and lenient else cells
        kind = situation(board, p)
        if kind == "other":
            good = None
        else:  # 該贏有沒有贏、該擋有沒有擋住（以模型自己的回答為準）
            good = err is None and {"win": win_solved, "block": block_solved}[kind](board, p, cells)
        log.append(
            {
                "kind": kind,
                "good": good,
                "move": [name(x) for x in cells],
                "illegal": err,
                "played": [name(x) for x in played],
                "seconds": round(time.time() - t, 1),
                "output": text,
            }
        )
        return played

    return player


def one_game(llm, log, opp, g, seed):
    """和 opp 下第 g 盤（偶數盤模型執黑），回傳這一盤的紀錄。"""
    rng = random.Random(f"{seed}-{opp}-{g}")  # 每一盤有自己的亂數，續跑時結果不變
    color = BLACK if g % 2 == 0 else WHITE
    del log[:]
    t = time.time()
    if color == BLACK:
        result, record = play_game(llm, PLAYERS[opp], rng)
    else:
        result, record = play_game(PLAYERS[opp], llm, rng)
    return {
        "opp": opp,
        "game": g,
        "color": "black" if color == BLACK else "white",
        "result": "draw" if result is None else "win" if result == color else "lose",
        "turns": len(record),
        "moves": [[name(x) for x in cells] for _, cells, _, _ in record],
        "llm": list(log),
        "seconds": round(time.time() - t, 1),
    }


def summarize(rows):
    """每個對手一行：寬鬆與嚴格的勝負、違規手數、該贏與該擋的把握率、每手時間。"""
    lines = []
    for opp in OPPONENTS:
        part = [r for r in rows if r["opp"] == opp]
        if not part:
            continue
        res = [r["result"] for r in part]
        clean = [r for r in part if not any(m["illegal"] for m in r["llm"])]
        strict_win = sum(r["result"] == "win" for r in clean)
        strict_draw = sum(r["result"] == "draw" for r in clean)
        moves = [m for r in part for m in r["llm"]]
        illegal = sum(m["illegal"] is not None for m in moves)
        win = [m["good"] for m in moves if m["kind"] == "win"]
        block = [m["good"] for m in moves if m["kind"] == "block"]
        sec = sum(m["seconds"] for m in moves) / max(len(moves), 1)
        lines.append(
            f"對 {opp}（{len(part)} 盤）：寬鬆 {res.count('win')} 勝 {res.count('lose')} 負 "
            f"{res.count('draw')} 未分勝負；嚴格 {strict_win} 勝 "
            f"{len(part) - strict_win - strict_draw} 負 {strict_draw} 未分勝負"
            f"（{len(part) - len(clean)} 盤有違規）；模型 {len(moves)} 手、違規 {illegal} 手；"
            f"該贏 {sum(win)}/{len(win)}、該擋 {sum(block)}/{len(block)}；每手 {sec:.1f} 秒"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_4BIT)
    ap.add_argument("--adapter-path", help="微調後的 adapter 資料夾；不給就是未微調的模型")
    ap.add_argument("--opp", nargs="+", choices=OPPONENTS, default=OPPONENTS)
    ap.add_argument("--games", type=int, default=40, help="每一個對手下幾盤（輪流執黑）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=300, help="未微調的模型請用 1000")
    ap.add_argument("--out", required=True, help="每盤結果的輸出檔（.jsonl，可續跑）")
    a = ap.parse_args()
    print("settings:", json.dumps(vars(a), ensure_ascii=False), flush=True)

    rows = []
    if os.path.exists(a.out):  # 續跑：已經下完的棋局不重下
        with open(a.out) as f:
            rows = [json.loads(line) for line in f]
    done = {(r["opp"], r["game"]) for r in rows}
    todo = [(opp, g) for opp in a.opp for g in range(a.games) if (opp, g) not in done]
    print(f"已完成 {len(done)} 盤，還要下 {len(todo)} 盤", flush=True)

    if todo:
        import mlx.core as mx
        from mlx_lm import load

        model, tok = load(a.model, adapter_path=a.adapter_path)
        log = []
        llm = make_llm_player(
            model, tok, log, a.max_tokens, prompt_fn=prompt_for_adapter(a.adapter_path)
        )
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a") as f:
            for opp, g in todo:
                row = one_game(llm, log, opp, g, a.seed)
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                bad = sum(m["illegal"] is not None for m in row["llm"])
                print(
                    f"{opp} {g} {row['color']} {row['result']} {row['turns']} 回合 "
                    f"模型 {len(row['llm'])} 手 違規 {bad} {row['seconds']:.0f} 秒",
                    flush=True,
                )
        print(f"peak memory {mx.get_peak_memory() / 2**30:.1f} GB")

    rows = [r for r in rows if r["opp"] in a.opp and r["game"] < a.games]
    print(summarize(rows))


if __name__ == "__main__":
    main()
