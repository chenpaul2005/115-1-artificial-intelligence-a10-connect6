"""六子棋規則、局面產生器與簡單啟發式對手（基準測試用）。"""

import random
import re

N = 19
COLS = "ABCDEFGHIJKLMNOPQRS"  # 19 欄，不跳過 I
EMPTY, BLACK, WHITE = 0, 1, 2
SYM = {EMPTY: ".", BLACK: "X", WHITE: "O"}
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def other(p):
    return BLACK if p == WHITE else WHITE


def name(cell):
    r, c = cell
    return f"{COLS[c]}{r + 1}"


def all_windows():
    """所有長度 6 的連線視窗（列表的列表）。"""
    out = []
    for r in range(N):
        for c in range(N):
            for dr, dc in DIRS:
                cells = [(r + dr * i, c + dc * i) for i in range(6)]
                if all(0 <= rr < N and 0 <= cc < N for rr, cc in cells):
                    out.append(cells)
    return out


WINDOWS = all_windows()
CELL_WINDOWS = {}
for _w in WINDOWS:
    for _cell in _w:
        CELL_WINDOWS.setdefault(_cell, []).append(_w)


class Board:
    def __init__(self):
        self.g = [[EMPTY] * N for _ in range(N)]
        self.moves = []  # 每回合的落子列表

    def copy(self):
        b = Board()
        b.g = [row[:] for row in self.g]
        b.moves = [m[:] for m in self.moves]
        return b

    def get(self, cell):
        return self.g[cell[0]][cell[1]]

    def put(self, cell, p):
        self.g[cell[0]][cell[1]] = p

    def empties(self):
        return [(r, c) for r in range(N) for c in range(N) if self.g[r][c] == EMPTY]

    def count(self, p):
        return sum(row.count(p) for row in self.g)

    def to_move(self):
        # 黑先下 1 子，之後每方每回合 2 子：黑子比白子多時輪白，否則輪黑
        return WHITE if self.count(BLACK) > self.count(WHITE) else BLACK

    def stones_this_turn(self):
        return 1 if self.count(BLACK) == 0 and self.count(WHITE) == 0 else 2

    def has_six(self, p):
        return any(all(self.get(x) == p for x in w) for w in WINDOWS)

    def threats(self, p):
        """p 下一回合可直接獲勝的視窗：≥4 子且沒有對方棋子。"""
        q = other(p)
        out = []
        for w in WINDOWS:
            vals = [self.get(x) for x in w]
            if q not in vals and vals.count(p) >= 4:
                out.append(w)
        return out

    def render(self):
        lines = ["    " + " ".join(COLS)]
        for r in range(N - 1, -1, -1):
            lines.append(f"{r + 1:>2}  " + " ".join(SYM[self.g[r][c]] for c in range(N)))
        return "\n".join(lines)


def parse_move(text):
    """取最後一個「落子：」行的座標。"""
    pat = re.compile(r"\b([A-Sa-s])\s*(1[0-9]|[1-9])\b")
    lines = [ln for ln in text.splitlines() if "落子" in ln]
    if not lines:
        return []  # 沒照格式回答，視為違規
    src = lines[-1].split("落子", 1)[1]
    return [(int(n) - 1, COLS.index(c.upper())) for c, n in pat.findall(src)]


def check_legal(board, cells, need):
    if len(cells) != need:
        return f"座標數量錯誤（需要 {need} 個，得到 {len(cells)} 個）"
    if len(set(cells)) != len(cells):
        return "重複座標"
    for cell in cells:
        if not (0 <= cell[0] < N and 0 <= cell[1] < N):
            return "超出棋盤"
        if board.get(cell) != EMPTY:
            return f"{name(cell)} 已有棋子"
    return None


# ---------- 啟發式對手 ----------

ATTACK = [0, 1, 6, 30, 400, 400, 10**6]
DEFEND = [0, 1, 5, 25, 300, 300, 0]


def cell_score(board, cell, p):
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
    for w in board.threats(p):
        gaps = [x for x in w if board.get(x) == EMPTY]
        cells = gaps[:2]
        if len(cells) < 2:
            extra = [x for x in board.empties() if x not in cells]
            cells += extra[: 2 - len(cells)]
        return cells
    return None


def bot_move(board, p, need, rng):
    if need == 2:
        win = winning_pair(board, p)
        if win:
            return win
    chosen = []
    b = board.copy()
    for _ in range(need):
        cands = near_cells(b)
        best = max(cands, key=lambda x: (cell_score(b, x, p), rng.random()))
        chosen.append(best)
        b.put(best, p)
    return chosen


def random_move(board, need, rng):
    return rng.sample(board.empties(), need)


# ---------- 戰術題產生器 ----------

def _random_line(rng):
    while True:
        r, c = rng.randrange(N), rng.randrange(N)
        dr, dc = rng.choice(DIRS)
        cells = [(r + dr * i, c + dc * i) for i in range(6)]
        if all(2 <= x[0] < N - 2 and 2 <= x[1] < N - 2 for x in cells):
            return cells




def make_win_puzzle(rng, filler=10):
    """輪到 p 下，p 有一條 6 格線上已有 4 子、2 格空：正解是補滿這 2 格。"""
    while True:
        b = Board()
        p = rng.choice([BLACK, WHITE])
        q = other(p)
        line = _random_line(rng)
        own = rng.sample(line, 4)
        for x in own:
            b.put(x, p)
        avoid = set(line)
        # 棋子數要符合「輪到 p」：輪黑時白比黑多 1，輪白時黑比白多 1
        ok = _fill_safe(b, q, filler + 5, rng, avoid)
        ok = ok and _fill_safe(b, p, filler, rng, avoid)
        if not ok:
            continue
        if b.count(p) != b.count(q) - 1:  # 輪到 p 時，p 比對方少 1 子
            continue
        if b.threats(q):
            continue
        return {"type": "win", "board": b, "player": p}


def make_block_puzzle(rng, filler=10):
    """輪到 p 下，對手 q 有一條 4 子威脅，p 自己沒有必勝：正解是擋住所有威脅。"""
    while True:
        b = Board()
        p = rng.choice([BLACK, WHITE])
        q = other(p)
        line = _random_line(rng)
        start = rng.randrange(0, 3)
        four = line[start : start + 4]  # 連續 4 子（活四型）
        for x in four:
            b.put(x, q)
        avoid = set(line)
        if not (_fill_safe(b, q, filler, rng, avoid)
                and _fill_safe(b, p, filler + 3, rng, avoid)):
            continue
        if b.count(p) != b.count(q) - 1:  # 輪到 p 時，p 比對方少 1 子
            continue
        if b.threats(p) or not b.threats(q):
            continue
        if not block_solutions_exist(b, p):
            continue
        return {"type": "block", "board": b, "player": p}


def _fill_safe(b, p, n, rng, avoid):
    """在 avoid 以外隨機補 n 子，不能多出六連或新的必勝線，題目才乾淨。"""
    base = len(b.threats(p))
    placed, tries = 0, 0
    while placed < n:
        tries += 1
        if tries > 5000:
            return False
        x = (rng.randrange(N), rng.randrange(N))
        if x in avoid or b.get(x) != EMPTY:
            continue
        b.put(x, p)
        if b.has_six(p) or len(b.threats(p)) > base:
            b.put(x, EMPTY)
            continue
        placed += 1
    return True


def block_solved(board, p, cells):
    b = board.copy()
    for x in cells:
        b.put(x, p)
    return not b.threats(other(p))


def win_solved(board, p, cells):
    b = board.copy()
    for x in cells:
        b.put(x, p)
    return b.has_six(p)


def block_solutions_exist(board, p):
    q = other(p)
    cand = sorted({x for w in board.threats(q) for x in w if board.get(x) == EMPTY})
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            if block_solved(board, p, [cand[i], cand[j]]):
                return True
    return False


def random_solve_rate(puzzle, rng, samples=3000):
    b, p = puzzle["board"], puzzle["player"]
    check = win_solved if puzzle["type"] == "win" else block_solved
    empt = b.empties()
    hits = sum(check(b, p, rng.sample(empt, 2)) for _ in range(samples))
    return hits / samples
