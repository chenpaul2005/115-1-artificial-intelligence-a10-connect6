"""六子棋規則：棋盤、座標、勝負判定、著手解析與合法性檢查。

座標慣例：欄用字母 A–S（共 19 欄，不跳過 I），列用數字 1–19，例如 K10。
程式內部以 (列索引, 欄索引) 表示一個點，兩者都從 0 開始。
"""

import re

N = 19
COLS = "ABCDEFGHIJKLMNOPQRS"  # 19 欄，不跳過 I
EMPTY, BLACK, WHITE = 0, 1, 2
SYM = {EMPTY: ".", BLACK: "X", WHITE: "O"}
FROM_SYM = {".": EMPTY, "X": BLACK, "O": WHITE}
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]  # 直、橫、兩種斜線


def other(p):
    """回傳對手的顏色。"""
    return BLACK if p == WHITE else WHITE


def name(cell):
    """把 (列索引, 欄索引) 轉成座標名稱，例如 (9, 10) → K10。"""
    r, c = cell
    return f"{COLS[c]}{r + 1}"


def all_windows():
    """列出棋盤上所有長度 6 的連線視窗（每個視窗是 6 個點）。"""
    out = []
    for r in range(N):
        for c in range(N):
            for dr, dc in DIRS:
                cells = [(r + dr * i, c + dc * i) for i in range(6)]
                if all(0 <= rr < N and 0 <= cc < N for rr, cc in cells):
                    out.append(cells)
    return out


WINDOWS = all_windows()

# 每個點所在的視窗，啟發式對手評分時使用
CELL_WINDOWS = {}
for _w in WINDOWS:
    for _cell in _w:
        CELL_WINDOWS.setdefault(_cell, []).append(_w)


class Board:
    """19×19 棋盤。g[列][欄] 的值是 EMPTY、BLACK 或 WHITE。"""

    def __init__(self):
        self.g = [[EMPTY] * N for _ in range(N)]

    def copy(self):
        b = Board()
        b.g = [row[:] for row in self.g]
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
        # 只有黑棋的第一手下 1 子
        return 1 if self.count(BLACK) == 0 and self.count(WHITE) == 0 else 2

    def has_six(self, p):
        """p 是否已連成 6 子（或更多）。"""
        return any(all(self.get(x) == p for x in w) for w in WINDOWS)

    def threats(self, p):
        """p 下一回合可直接獲勝的視窗：已有 4 子以上，且沒有對方棋子。"""
        q = other(p)
        out = []
        for w in WINDOWS:
            vals = [self.get(x) for x in w]
            if q not in vals and vals.count(p) >= 4:
                out.append(w)
        return out

    def render(self):
        """畫成文字棋盤：最上面是第 19 列，X 為黑、O 為白、. 為空點。"""
        lines = ["    " + " ".join(COLS)]
        for r in range(N - 1, -1, -1):
            lines.append(f"{r + 1:>2}  " + " ".join(SYM[self.g[r][c]] for c in range(N)))
        return "\n".join(lines)

    def to_rows(self):
        """轉成 19 個字串存檔用；rows[0] 是第 1 列，每個字元依序是 A–S 欄。"""
        return ["".join(SYM[v] for v in row) for row in self.g]

    @classmethod
    def from_rows(cls, rows):
        """從 to_rows() 的格式還原棋盤。"""
        b = cls()
        b.g = [[FROM_SYM[ch] for ch in row] for row in rows]
        return b


def parse_move(text):
    """從模型的回答中取出最後一個「落子：」行的座標。"""
    pat = re.compile(r"\b([A-Sa-s])\s*(1[0-9]|[1-9])\b")
    lines = [ln for ln in text.splitlines() if "落子" in ln]
    if not lines:
        return []  # 沒照格式回答，視為違規
    src = lines[-1].split("落子", 1)[1]
    return [(int(n) - 1, COLS.index(c.upper())) for c, n in pat.findall(src)]


def check_legal(board, cells, need):
    """檢查著手是否合法。合法回傳 None，否則回傳違規原因。"""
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
