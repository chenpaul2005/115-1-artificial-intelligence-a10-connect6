"""對照組：對手程式在測試題組上的表現（不需要模型，幾秒內完成）。

--bot heuristic（預設）是啟發式對手，--bot search 是搜尋對手。
加上 --random 會另外估計「隨機下 2 子」的解題機率；每題抽樣 3,000 次，
200 題約需數分鐘。

執行（在 Project/ 內）：
    python -m connect6.eval_bot
    python -m connect6.eval_bot --bot search --test data/connect6/test_v2.jsonl
"""

import argparse
import random

from .bots import bot_move
from .paths import TEST_SET
from .puzzles import TYPES, is_solved, load_puzzles, random_solve_rate
from .search import search_move

BOTS = {"heuristic": bot_move, "search": search_move}
BOT_NAME = {"heuristic": "啟發式", "search": "搜尋"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=TEST_SET)
    ap.add_argument("--bot", choices=list(BOTS), default="heuristic")
    ap.add_argument("--random", action="store_true", help="另外估計隨機下法的解題機率（較慢）")
    a = ap.parse_args()

    puzzles = load_puzzles(a.test)
    for i, pz in enumerate(puzzles):
        # 每一題都用新的亂數產生器，結果才不受題目順序影響
        move = BOTS[a.bot](pz["board"], pz["player"], 2, random.Random(0))
        pz["bot_solved"] = is_solved(pz, move)
        if a.random:
            pz["random_rate"] = random_solve_rate(pz, random.Random(i))

    sources = list(dict.fromkeys(pz["source"] for pz in puzzles))  # 依出現順序，不重複
    for source in sources + ["all"] if len(sources) > 1 else sources:
        part = [pz for pz in puzzles if source == "all" or pz["source"] == source]
        print(f"{source}（{len(part)} 題）")
        for kind in TYPES:
            group = [pz for pz in part if pz["type"] == kind]
            if not group:
                continue
            solved = sum(pz["bot_solved"] for pz in group)
            line = f"  {kind:6}: {BOT_NAME[a.bot]} {solved}/{len(group)}"
            if a.random:
                rate = sum(pz["random_rate"] for pz in group) / len(group)
                line += f"，隨機下的解題機率 {rate:.2%}"
            print(line)


if __name__ == "__main__":
    main()
