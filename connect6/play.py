"""完整對局：讓兩個對手程式下完一盤棋，並統計彼此的勝率。

對手（player）是一個函式 f(board, p, need, last, rng) → 這一手要下的點。
這裡提供三種程式對手：random（隨機）、heuristic（啟發式）、search（搜尋）。
之後把語言模型包成同樣的函式，就能用同一個迴圈和這些對手對局。

為了讓每一盤棋不一樣，開局的前幾手（預設 2 回合）隨機下在棋盤中央附近。

執行（在 Project/ 內；不需要模型）：
    python -m connect6.play --games 20
"""

import argparse
import random
import time

from .bots import bot_move, random_move
from .rules import BLACK, EMPTY, WHITE, Board, N, check_legal, name, other
from .search import search_move

PLAYERS = {
    "random": lambda board, p, need, last, rng: random_move(board, need, rng),
    "heuristic": lambda board, p, need, last, rng: bot_move(board, p, need, rng),
    "search": lambda board, p, need, last, rng: search_move(board, p, need, rng),
}


def opening_move(board, need, rng, radius=3):
    """開局用的隨機著手：下在棋盤中央 7×7 範圍內的空點。"""
    mid = N // 2
    cells = [
        (r, c)
        for r in range(mid - radius, mid + radius + 1)
        for c in range(mid - radius, mid + radius + 1)
        if board.get((r, c)) == EMPTY
    ]
    return rng.sample(cells, need)


def play_game(black, white, rng, opening_turns=2, max_turns=80):
    """下一盤棋。回傳（結果, 紀錄）。

    結果是 BLACK、WHITE（獲勝的一方）或 None（下滿 max_turns 回合仍未分勝負）。
    下出違規著手的一方直接判負。紀錄的每一筆是（輪到誰, 著手, 下之前的棋盤, 對手上一手）。
    """
    players = {BLACK: black, WHITE: white}
    board, last, record = Board(), None, []
    for turn in range(max_turns):
        p, need = board.to_move(), board.stones_this_turn()
        if turn < opening_turns:
            cells = opening_move(board, need, rng)
        else:
            cells = players[p](board, p, need, last, rng)
        record.append((p, cells, board.copy(), last))
        if check_legal(board, cells, need) is not None:
            return other(p), record
        for x in cells:
            board.put(x, p)
        if board.has_six(p):
            return p, record
        last = cells
    return None, record


def show(record):
    """把一盤棋的紀錄印成一行（除錯用）。"""
    return " ".join("/".join(name(x) for x in cells) for _, cells, _, _ in record)


def match(name_a, name_b, games, seed):
    """a 與 b 對局 games 盤（輪流執黑），回傳 a 的（勝, 負, 未分勝負）。"""
    rng = random.Random(seed)
    a, b = PLAYERS[name_a], PLAYERS[name_b]
    win = lose = draw = 0
    for g in range(games):
        a_color = BLACK if g % 2 == 0 else WHITE
        result, _ = play_game(a, b, rng) if a_color == BLACK else play_game(b, a, rng)
        if result is None:
            draw += 1
        elif result == a_color:
            win += 1
        else:
            lose += 1
    return win, lose, draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20, help="每一組對手下幾盤（輪流執黑）")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    for x, y in (("heuristic", "random"), ("search", "random"), ("search", "heuristic")):
        t = time.time()
        win, lose, draw = match(x, y, a.games, a.seed)
        print(
            f"{x} 對 {y}：{win} 勝 {lose} 負 {draw} 未分勝負"
            f"（{a.games} 盤，{time.time() - t:.0f} 秒）"
        )


if __name__ == "__main__":
    main()
