"""對手程式：啟發式對手與隨機對手。

啟發式對手的做法：
1. 如果這一手能直接連成六子，就直接獲勝。
2. 否則替棋子附近的每個空點評分，選分數最高的點。
   分數來自通過該點的每個 6 格視窗：自己的子越多、或對手的子越多，分數越高。
"""

from .rules import CELL_WINDOWS, EMPTY, N, other

# 索引是「下了這一子之後，視窗內的子數」
ATTACK = [0, 1, 6, 30, 400, 400, 10**6]  # 進攻：自己在視窗內的子數
DEFEND = [0, 1, 5, 25, 300, 300, 0]  # 防守：對手在視窗內的子數


def cell_score(board, cell, p):
    """p 下在 cell 的分數（進攻分數＋防守分數）。"""
    q = other(p)
    s = 0
    for w in CELL_WINDOWS[cell]:
        vals = [board.get(x) for x in w]
        if q not in vals:
            s += ATTACK[vals.count(p) + 1]
        if p not in vals:
            s += DEFEND[vals.count(q) + 1] if vals.count(q) + 1 < 6 else 10**5
    return s


def near_cells(board, dist=2):
    """已有棋子周圍 dist 格內的空點；空棋盤時回傳中心點。"""
    stones = [(r, c) for r in range(N) for c in range(N) if board.g[r][c] != EMPTY]
    if not stones:
        return [(N // 2, N // 2)]
    out = set()
    for r, c in stones:
        for dr in range(-dist, dist + 1):
            for dc in range(-dist, dist + 1):
                x = (r + dr, c + dc)
                if 0 <= x[0] < N and 0 <= x[1] < N and board.get(x) == EMPTY:
                    out.add(x)
    return list(out)


def winning_pair(board, p):
    """如果 p 這一手下 2 子就能獲勝，回傳這 2 個點；否則回傳 None。"""
    for w in board.threats(p):
        gaps = [x for x in w if board.get(x) == EMPTY]
        cells = gaps[:2]
        if len(cells) < 2:  # 只差 1 子時，第 2 子隨便補一個空點
            extra = [x for x in board.empties() if x not in cells]
            cells += extra[: 2 - len(cells)]
        return cells
    return None


def bot_move(board, p, need, rng):
    """啟發式對手的著手（need 是這一手要下的子數）。"""
    if need == 2:
        win = winning_pair(board, p)
        if win:
            return win
    chosen = []
    b = board.copy()
    for _ in range(need):
        cands = near_cells(b)
        # 分數相同時用亂數決定
        best = max(cands, key=lambda x: (cell_score(b, x, p), rng.random()))
        chosen.append(best)
        b.put(best, p)
    return chosen


def random_move(board, need, rng):
    """隨機對手：從空點中隨機選 need 個。"""
    return rng.sample(board.empties(), need)
