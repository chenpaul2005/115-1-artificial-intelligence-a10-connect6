"""產生固定的正式測試題組，之後所有模型都用同一份檔案評估。

test_v1（200 題，題型 win、block）：
- pilot40：試驗時使用的 40 題（seed 2026，一步取勝 20 題＋必須防守 20 題）。
  保留它們，新結果才能和期中 Proposal 報告過的數字直接比較。
- new：另外 160 題（seed 2027，兩種題型各 80 題）。

test_v2（300 題，seed 2028）：階段 2 新增的三種題型 block2、race、force 各 100 題，
題號接在 test_v1 之後（t201–t500）。test_v1 不會被改動。

測試題只用來評估，不可以拿來訓練；make_data.py 產生訓練資料時會排除這些題目。

執行（在 Project/ 內）：
    python -m connect6.make_testset          # test_v1
    python -m connect6.make_testset --v2     # test_v2（需要先有 test_v1）
"""

import argparse
import os
import random

from .paths import DATA_DIR, TEST_SET, TEST_SET_V2
from .puzzles import (
    MAKERS,
    is_solved,
    load_puzzles,
    position_key,
    puzzle_key,
    save_puzzles,
    threat_lines,
    to_dict,
)
from .rules import EMPTY, other
from .search import analyze, forcing_moves, min_block

PILOT_SEED, PILOT_EACH = 2026, 20
NEW_SEED, NEW_EACH = 2027, 80
V2_SEED, V2_EACH = 2028, 100
V2_TYPES = ("block2", "race", "force")


def generate(rng, n_each, seen):
    """產生 n_each 題取勝＋n_each 題防守；跳過已經出現過的題目。"""
    out = []
    for kind in ("win", "block"):
        made = 0
        while made < n_each:
            pz = MAKERS[kind](rng)
            key = puzzle_key(pz)
            if key in seen:
                continue
            seen.add(key)
            out.append(pz)
            made += 1
    return out


def check_puzzle(pz):
    """確認題目符合題型：輪到的人正確、威脅的情況符合題型、而且至少有一組解。"""
    b, p, kind = pz["board"], pz["player"], pz["type"]
    q = other(p)
    assert b.to_move() == p, "棋子數與輪到的人不符"
    if kind in ("win", "block"):
        side = p if kind == "win" else q  # 取勝題看自己的威脅，防守題看對手的
        gaps = sorted({x for w in b.threats(side) for x in w if b.get(x) == EMPTY})
        assert gaps, "找不到威脅"
        pairs = [[a, d] for i, a in enumerate(gaps) for d in gaps[i + 1 :]]
        assert any(is_solved(pz, pair) for pair in pairs), "這一題沒有解"
        return
    if kind == "block2":
        assert not b.threats(p), "自己不應該有威脅"
        assert len(threat_lines(b, q)) == 2, "對手的威脅應該在兩條線上"
        assert min_block(b, b.threats(q)) == 2, "應該剛好需要 2 子才擋得住"
    elif kind == "race":
        assert b.threats(p) and b.threats(q), "雙方都應該有威脅"
    elif kind == "force":
        assert not b.threats(p) and not b.threats(q), "雙方都不應該有威脅"
        assert forcing_moves(b, p, first=True), "找不到必勝手"
    # 搜尋程式的著手必須能解出這一題
    assert is_solved(pz, analyze(b, p, 2, random.Random(0))[1]), "搜尋程式解不出這一題"


def make_v1():
    seen = set()
    pilot = generate(random.Random(PILOT_SEED), PILOT_EACH, seen)
    new = generate(random.Random(NEW_SEED), NEW_EACH, seen)

    rows = []
    for source, puzzles in (("pilot40", pilot), ("new", new)):
        for pz in puzzles:
            check_puzzle(pz)
            rows.append(to_dict(pz, id=f"t{len(rows) + 1:03d}", source=source))

    os.makedirs(DATA_DIR, exist_ok=True)
    save_puzzles(TEST_SET, rows)
    for source in ("pilot40", "new"):
        part = [r for r in rows if r["source"] == source]
        wins = sum(r["type"] == "win" for r in part)
        print(f"{source}: {len(part)} 題（取勝 {wins}、防守 {len(part) - wins}）")
    print(f"共 {len(rows)} 題，沒有重複，已寫入 {TEST_SET}")


def make_v2():
    v1 = load_puzzles(TEST_SET)
    seen = {position_key(pz) for pz in v1}  # 不可以和 test_v1 的局面重複
    rng = random.Random(V2_SEED)
    rows = []
    for kind in V2_TYPES:
        made = 0
        while made < V2_EACH:
            pz = MAKERS[kind](rng)
            key = position_key(pz)
            if key in seen:
                continue
            seen.add(key)
            check_puzzle(pz)
            rows.append(to_dict(pz, id=f"t{len(v1) + len(rows) + 1:03d}", source="v2"))
            made += 1
    save_puzzles(TEST_SET_V2, rows)
    counts = "、".join(f"{k} {V2_EACH}" for k in V2_TYPES)
    print(f"v2: {len(rows)} 題（{counts}），沒有重複，已寫入 {TEST_SET_V2}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true", help="產生 test_v2（預設產生 test_v1）")
    a = ap.parse_args()
    make_v2() if a.v2 else make_v1()


if __name__ == "__main__":
    main()
