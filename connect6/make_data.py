"""產生監督式微調資料：題目與正解都由規則程式自動產生，不需要人工標註。

每一筆是 {"prompt": 題目, "completion": 理由＋落子}。
訓練題用 seed 1、驗證題用 seed 2；凡是出現在測試題組的題目一律跳過。

兩種組成（--mix）：
- v1（預設，試驗時的做法）：取勝題與防守題交替出現，正解由題目的定義直接得到。
- v2（階段 2）：每 20 筆依固定比例混合五種戰術題各 3 筆＋對局局面 5 筆
  （搜尋程式和各種對手下棋時遇到的局面），正解與理由都來自搜尋程式。
  --n 可以一次給好幾個筆數：只產生最大的那一份，較小的直接取前面幾筆，
  所以 400 筆包含在 2,000 筆裡、2,000 筆包含在 10,000 筆裡，
  「資料量」實驗才不會同時換了題目。
  加上 --answer scan 時局面完全相同，只是標準回答在理由之前多兩行，先列出
  雙方各有哪些威脅（見 scan()）。

執行（在 Project/ 內）：
    python -m connect6.make_data --n 400 --fmt list
    → data/connect6/sft_list_400/train.jsonl、valid.jsonl
    python -m connect6.make_data --mix v2 --n 400 2000 10000 --fmt list
    → data/connect6/sft_list_v2_400/、sft_list_v2_2000/、sft_list_v2_10000/
    python -m connect6.make_data --mix v2 --answer scan --n 400 --fmt list
    → data/connect6/sft_list_v2scan_400/
"""

import argparse
import json
import os
import random

from .paths import DATA_DIR, TEST_SET, TEST_SETS
from .play import PLAYERS, play_game
from .prompts import FORMATS, build_prompt
from .puzzles import (
    MAKERS,
    block_solved,
    is_solved,
    load_puzzles,
    make_block_puzzle,
    make_win_puzzle,
    position_key,
    puzzle_key,
)
from .rules import BLACK, EMPTY, WHITE, name, other
from .search import analyze, line_of, new_threats

TRAIN_SEED, VALID_SEED, N_VALID = 1, 2, 40
DIR_NAME = {(1, 0): "直線", (0, 1): "橫線", (1, 1): "右上斜線", (1, -1): "左上斜線"}

# v2：每 20 筆的題型順序（五種戰術題各 3 筆、對局局面 5 筆）
TACTICS = ["win", "block", "block2", "race", "force", "play"]
PATTERN = TACTICS * 3 + ["play", "play"]
N_VALID_V2 = 60
OPPONENTS = ["random", "heuristic", "heuristic", "search", "search"]  # 對局局面的對手
COUNT = {1: "一", 2: "兩", 3: "三", 4: "四", 5: "五"}
SIDE = {BLACK: "黑棋", WHITE: "白棋"}


def direction(w):
    """一個視窗的方向名稱。"""
    return DIR_NAME[(w[1][0] - w[0][0], w[1][1] - w[0][1])]


def label(pz):
    """這一題的標準回答：一句繁體中文理由，加上「落子：」行。"""
    b, p = pz["board"], pz["player"]
    if pz["type"] == "win":
        w = b.threats(p)[0]
        gaps = [x for x in w if b.get(x) == EMPTY]
        stones = "、".join(name(x) for x in w if b.get(x) == p)
        reason = (
            f"我方在{direction(w)}上已有四子（{stones}），"
            f"補上 {name(gaps[0])}、{name(gaps[1])} 連成六子獲勝。"
        )
        move = gaps
    else:
        q = other(p)
        w = b.threats(q)[0]
        cand = sorted({x for t in b.threats(q) for x in t if b.get(x) == EMPTY})
        # 依座標順序找第一組能擋住所有威脅的 2 個點
        pairs = ([a, d] for i, a in enumerate(cand) for d in cand[i + 1 :])
        move = next(pair for pair in pairs if block_solved(b, p, pair))
        stones = "、".join(name(x) for x in w if b.get(x) == q)
        reason = (
            f"對手在{direction(w)}上已有四子（{stones}），"
            f"擋在 {name(move[0])}、{name(move[1])}，對手就無法連成六子。"
        )
    return f"理由：{reason}\n落子：{name(move[0])} {name(move[1])}"


def make(n, seed, fmt, exclude):
    """產生 n 筆資料。exclude 是不可以出現的題目 key（測試題與已產生的題目）。"""
    rng = random.Random(seed)
    rows, skipped = [], 0
    for i in range(n):
        while True:
            pz = make_win_puzzle(rng) if i % 2 == 0 else make_block_puzzle(rng)
            key = puzzle_key(pz)
            if key not in exclude:
                break
            skipped += 1
        exclude.add(key)
        prompt = build_prompt(fmt, pz["board"], pz["player"], 2, None, think=False)
        rows.append({"prompt": prompt, "completion": label(pz) + "<|im_end|>"})
    return rows, skipped


# ---------- v2：搜尋程式產生正解與理由 ----------


def strongest(windows, board, p):
    """每條線各取一個 p 的子數最多的視窗，回傳 [(方向名稱, 那個視窗裡 p 的棋子)]。"""
    best = {}
    for w in windows:
        stones = [x for x in w if board.get(x) == p]
        line = line_of(w)
        if line not in best or len(stones) > len(best[line][1]):
            best[line] = (direction(w), stones)
    return list(best.values())


def describe(lines):
    """把幾條線寫成文字，例如「橫線（H8、I8、J8、K8）、直線（…）」。"""
    return "、".join(f"{d}（{'、'.join(name(x) for x in stones)}）" for d, stones in lines)


def explain(board, p, kind, cells):
    """依著手的種類寫出一句繁體中文理由（v2 資料使用）。"""
    q = other(p)
    a, b = name(cells[0]), name(cells[-1])
    if kind == "first":
        return "棋盤是空的，黑棋第一手下在中央。"
    if kind == "win":
        # 找出這一手補滿的那條線
        w = next(w for w in board.threats(p) if all(board.get(x) == p or x in cells for x in w))
        own = [x for x in w if board.get(x) == p]
        gaps = [x for x in w if board.get(x) == EMPTY]
        stones = "、".join(name(x) for x in own)
        start = "對手雖然也有威脅，但輪到我方，可以先獲勝。" if board.threats(q) else ""
        if len(gaps) == 2:
            end = f"補上 {name(gaps[0])}、{name(gaps[1])} 連成六子獲勝。"
        else:
            extra = next(x for x in cells if x != gaps[0])
            end = f"補上 {name(gaps[0])} 就連成六子獲勝，另一子下在 {name(extra)}。"
        return f"{start}我方在{direction(w)}上已有{COUNT[len(own)]}子（{stones}），{end}"
    if kind == "block":
        threats = board.threats(q)
        lines = strongest(threats, board, q)
        if len(lines) == 1:
            start = f"對手在{lines[0][0]}上已有{COUNT[len(lines[0][1])]}子"
            start += f"（{'、'.join(name(x) for x in lines[0][1])}），"
        else:
            start = f"對手有{COUNT[len(lines)]}條威脅：{describe(lines)}。"
        used = [x for x in cells if any(x in w for w in threats)]  # 真正用來擋的子
        if len(used) == 2:
            return f"{start}擋在 {a}、{b}，對手就無法連成六子。"
        free = next(x for x in cells if x not in used)
        return f"{start}下 {name(used[0])} 就能擋住，另一子下在 {name(free)} 發展我方的連線。"
    if kind == "force":
        b2 = board.copy()
        for x in cells:
            b2.put(x, p)
        lines = strongest(new_threats(board, p, cells), b2, p)
        return (
            f"下 {a}、{b} 之後，我方同時有{COUNT[len(lines)]}條威脅：{describe(lines)}。"
            "對手 2 子無法全部擋住，下一回合我方必勝。"
        )
    return f"目前雙方都沒有可以直接獲勝的威脅，下 {a}、{b} 發展我方的連線並限制對手。"


def scan(board, p):
    """作答前先列出雙方的威脅（--answer scan），共兩行。

    先寫明自己是哪一色、雙方各有哪些威脅，再寫理由。目的是讓模型先分清楚威脅
    是誰的，再決定要取勝還是防守，而不是一開頭就套用最常見的句型。
    """
    out = []
    for who, x in (("我方", p), ("對手", other(p))):
        lines = strongest(board.threats(x), board, x)
        out.append(f"{who}（{SIDE[x]}）的威脅：{describe(lines) if lines else '無'}")
    return "\n".join(out) + "\n"


def game_examples(rng):
    """不斷下新的對局，逐一產生「輪到搜尋程式下」的局面與它的著手。"""
    while True:
        log = []

        def teacher(board, p, need, last, r, log=log):
            kind, cells = analyze(board, p, need, r)
            log.append(
                {"type": "play", "board": board.copy(), "player": p, "need": need, "last": last}
                | {"kind": kind, "move": cells}
            )
            return cells

        opponent = PLAYERS[rng.choice(OPPONENTS)]
        turns = rng.choice([0, 1, 2, 3])  # 開局隨機下幾回合，讓每一盤不一樣
        if rng.choice([BLACK, WHITE]) == BLACK:  # 搜尋程式這一盤執黑或執白
            play_game(teacher, opponent, rng, opening_turns=turns)
        else:
            play_game(opponent, teacher, rng, opening_turns=turns)
        # 已經擋不住的局面（lost）沒有好的著手可以學，不放進資料
        yield from (e for e in log if e["kind"] != "lost")


WANT = {"win": "win", "race": "win", "block": "block", "block2": "block", "force": "force"}


def tactic_example(kind, rng):
    """出一題戰術題，並由搜尋程式作答。"""
    pz = MAKERS[kind](rng)
    found, move = analyze(pz["board"], pz["player"], 2, rng)
    # 搜尋程式的答案必須符合題型，而且通過解題檢查
    assert found == WANT[kind] and is_solved(pz, move), "搜尋程式的答案不符合題型"
    return pz | {"need": 2, "last": None, "kind": found, "move": move}


def make_v2(n, seed, fmt, exclude, scan_first=False):
    """產生 n 筆 v2 資料。exclude 是不可以出現的局面（測試題與已產生的局面）。

    scan_first=True 時，標準回答在理由之前先列出雙方的威脅；局面與著手不變。
    """
    rng = random.Random(seed)
    games = game_examples(rng)
    rows, skipped = [], 0
    for i in range(n):
        kind = PATTERN[i % len(PATTERN)]
        while True:
            ex = next(games) if kind == "play" else tactic_example(kind, rng)
            key = position_key(ex)
            if key not in exclude:
                break
            skipped += 1
        exclude.add(key)
        prompt = build_prompt(fmt, ex["board"], ex["player"], ex["need"], ex["last"], think=False)
        reason = explain(ex["board"], ex["player"], ex["kind"], ex["move"])
        answer = " ".join(name(x) for x in ex["move"])
        head = scan(ex["board"], ex["player"]) if scan_first else ""
        rows.append(
            {
                "prompt": prompt,
                "completion": f"{head}理由：{reason}\n落子：{answer}<|im_end|>",
                "type": kind,
                "kind": ex["kind"],
            }
        )
    return rows, skipped


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[400], help="訓練資料筆數（v2 可給多個）")
    ap.add_argument("--fmt", choices=FORMATS, default="list", help="棋盤呈現方式")
    ap.add_argument("--mix", choices=["v1", "v2"], default="v1", help="資料組成")
    ap.add_argument(
        "--answer",
        choices=["plain", "scan"],
        default="plain",
        help="標準回答的寫法（只有 v2）：plain＝理由＋落子；scan＝先列出雙方的威脅",
    )
    ap.add_argument("--out", help="輸出資料夾（只給一個筆數時才能用）")
    a = ap.parse_args()

    if a.mix == "v1":
        assert len(a.n) == 1, "v1 一次只能產生一種筆數"
        out = a.out or f"{DATA_DIR}/sft_{a.fmt}_{a.n[0]}"
        os.makedirs(out, exist_ok=True)
        exclude = {puzzle_key(pz) for pz in load_puzzles(TEST_SET)}
        for split, n, seed in (("train", a.n[0], TRAIN_SEED), ("valid", N_VALID, VALID_SEED)):
            rows, skipped = make(n, seed, a.fmt, exclude)
            write(f"{out}/{split}.jsonl", rows)
            print(f"{split}: {len(rows)} 筆，跳過重複 {skipped} 題 → {out}/{split}.jsonl")
        return

    # v2：排除兩份測試題組的局面；訓練資料只產生最大的一份，較小的取前面幾筆
    exclude = {position_key(pz) for path in TEST_SETS for pz in load_puzzles(path)}
    scan_first = a.answer == "scan"
    tag = "v2scan" if scan_first else "v2"
    train, skipped_train = make_v2(max(a.n), TRAIN_SEED, a.fmt, exclude, scan_first)
    valid, skipped_valid = make_v2(N_VALID_V2, VALID_SEED, a.fmt, exclude, scan_first)
    print(f"train: {len(train)} 筆（跳過重複 {skipped_train}），valid: {len(valid)} 筆")
    for n in a.n:
        out = a.out if a.out and len(a.n) == 1 else f"{DATA_DIR}/sft_{a.fmt}_{tag}_{n}"
        os.makedirs(out, exist_ok=True)
        write(f"{out}/train.jsonl", train[:n])
        write(f"{out}/valid.jsonl", valid)
        print(f"  {n} 筆 → {out}/")


if __name__ == "__main__":
    main()
