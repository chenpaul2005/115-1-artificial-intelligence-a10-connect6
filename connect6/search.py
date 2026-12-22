"""搜尋對手：以「威脅」為中心的搜尋程式，用來產生正解，也當作對局的對手。

六子棋每回合下 2 子，所以「威脅」是指某個 6 格視窗裡已有 4 子以上、而且沒有
對方的子：放著不管，下一回合補滿就連成六子。搜尋程式依序檢查：

1. win   ：自己有威脅 → 直接補滿獲勝。
2. block ：對手有威脅 → 找出能擋住「所有」威脅的下法
           （啟發式對手一次只看一子，常常漏擋）。
3. force ：必勝手 → 下 2 子之後同時形成好幾個威脅，對手 2 子擋不完，下一回合必勝。
4. quiet ：以上都沒有 → 從啟發式分數高的幾種下法裡，挑一個不會讓對手下一回合
           有必勝手的。

也就是往後看「我下 → 對手下 → 我獲勝」這三步；更長的連續威脅不搜尋。
"""

from collections import Counter

from .bots import bot_move, cell_score, near_cells
from .rules import EMPTY, WINDOWS, other

# 每個點所在的視窗編號（WINDOWS 的索引）
CELL_IDX = {}
for _i, _w in enumerate(WINDOWS):
    for _cell in _w:
        CELL_IDX.setdefault(_cell, []).append(_i)


def line_of(w):
    """視窗所在的直線：（方向, 這條線的編號）。同一條線上的視窗會得到相同的值。"""
    (r0, c0), (r1, c1) = w[0], w[1]
    d = (r1 - r0, c1 - c0)
    key = {(1, 0): c0, (0, 1): r0, (1, 1): r0 - c0, (1, -1): r0 + c0}[d]
    return (d, key)


def window_counts(board, p):
    """每個視窗內 p 的子數；視窗內有對手的子時記為 -1（這個視窗無法連成六子）。"""
    q = other(p)
    out = []
    for w in WINDOWS:
        vals = [board.get(x) for x in w]
        out.append(-1 if q in vals else vals.count(p))
    return out


def min_block(board, windows, placed=()):
    """最少要幾子才能擋住 windows 裡所有的威脅；2 子也擋不住時回傳 3。

    placed 是剛下、但還沒放上 board 的點（那些點已經不是空點）。
    做法：第 1 子一定要下在第一個視窗的空點；剩下還沒擋到的視窗，
    必須全部被第 2 子擋住。
    """

    def gaps(w):
        return [x for x in w if board.get(x) == EMPTY and x not in placed]

    if not windows:
        return 0
    best = 3
    for a in gaps(windows[0]):
        rest = [w for w in windows if a not in w]
        if not rest:
            return 1
        if any(all(b in w for w in rest) for b in gaps(rest[0])):
            best = 2
    return best


def new_threats(board, p, cells):
    """p 下了 cells 之後的所有威脅視窗（board 不會被改動）。"""
    b = board.copy()
    for x in cells:
        b.put(x, p)
    return b.threats(p)


def is_forcing(board, p, cells):
    """p 下了 cells 之後，對手是否 2 子擋不住（p 下一回合必勝）。"""
    return min_block(board, new_threats(board, p, cells), cells) == 3


def forcing_moves(board, p, first=False):
    """找出所有必勝手：下 2 子之後的威脅，對手 2 子擋不完。

    前提：p 目前沒有威脅（有的話直接獲勝就好）。first=True 時找到一個就回傳。
    為了速度，先算好每個視窗的子數，每種下法只重算經過那 2 個點的視窗。
    """
    cnt = window_counts(board, p)
    # 只有「沒有對手的子、而且已有 2 子以上」的視窗，才可能在這一手變成威脅
    useful = {}
    for cell in board.empties():
        ws = [i for i in CELL_IDX[cell] if cnt[i] >= 2]
        if ws:
            useful[cell] = ws
    cands = sorted(useful)
    out = []
    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            new = {w: cnt[w] + 1 for w in useful[a]}
            for w in useful[b]:
                new[w] = new.get(w, cnt[w]) + 1
            made = [WINDOWS[w] for w, c in new.items() if c >= 4]
            # 至少要有 2 個威脅視窗，對手才可能擋不完
            if len(made) >= 2 and min_block(board, made, (a, b)) == 3:
                out.append([a, b])
                if first:
                    return out
    return out


def pair_score(board, p, cells):
    """依序下 cells 的啟發式分數總和（用來在同樣有效的下法之間做選擇）。"""
    b = board.copy()
    total = 0
    for x in cells:
        total += cell_score(b, x, p)
        b.put(x, p)
    return total


def best_extra(board, p, placed):
    """已經決定下 placed 之後，另一子下在啟發式分數最高的點。"""
    b = board.copy()
    for x in placed:
        b.put(x, p)
    return max(sorted(near_cells(b)), key=lambda x: cell_score(b, x, p))


def win_move(board, p):
    """能直接獲勝的下法；沒有就回傳 None。"""
    threats = board.threats(p)
    if not threats:
        return None
    # 優先選剛好缺 2 子的視窗，這樣 2 子都有用到
    w = max(threats, key=lambda w: sum(board.get(x) == EMPTY for x in w))
    cells = [x for x in w if board.get(x) == EMPTY]
    if len(cells) == 1:  # 只缺 1 子時，另一子下在分數最高的點
        cells.append(best_extra(board, p, cells))
    return cells


def block_moves(board, p):
    """所有能擋住對手全部威脅的 2 子下法。"""
    threats = board.threats(other(p))
    cand = sorted({x for w in threats for x in w if board.get(x) == EMPTY})
    moves = []
    for i, a in enumerate(cand):
        if all(a in w for w in threats):  # 1 子就夠，另一子可以自由運用
            moves.append([a, best_extra(board, p, [a])])
        for b in cand[i + 1 :]:
            if all(a in w or b in w for w in threats):
                moves.append([a, b])
    return moves


def quiet_moves(board, p, rng, top=4):
    """沒有戰術著手時的候選下法：啟發式分數高的幾種 2 子組合，分數高的在前。"""
    q = other(p)
    pairs = {}

    def add(a, b):
        if a != b:
            pairs[frozenset((a, b))] = [a, b]

    def ranked(b, n):
        cells = sorted(near_cells(b))
        return sorted(cells, key=lambda x: (-cell_score(b, x, p), rng.random()))[:n]

    for a in ranked(board, top):
        b2 = board.copy()
        b2.put(a, p)
        for b in ranked(b2, 3):
            add(a, b)
    # 對手如果已經有必勝手，把他最常用到的關鍵點也列入候選（搶先佔住）
    key_cells = Counter(x for move in forcing_moves(board, q) for x in move)
    keys = [x for x, _ in key_cells.most_common(4)]
    for i, a in enumerate(keys):
        add(a, best_extra(board, p, [a]))
        for b in keys[i + 1 :]:
            add(a, b)
    return sorted(pairs.values(), key=lambda m: -pair_score(board, p, m))


def analyze(board, p, need, rng):
    """回傳（著手種類, 著手）。種類是 first、win、block、lost、force、quiet 之一。

    lost 表示對手的威脅已經擋不住（這一局輸定了），此時仍回傳一個盡量擋的下法。
    """
    q = other(p)
    if need == 1:
        return "first", bot_move(board, p, 1, rng)

    win = win_move(board, p)
    if win:
        return "win", win

    def safe(move):
        """下了 move 之後，對手下一回合沒有必勝手。"""
        b = board.copy()
        for x in move:
            b.put(x, p)
        return not forcing_moves(b, q, first=True)

    if board.threats(q):
        moves = block_moves(board, p)
        if not moves:
            return "lost", bot_move(board, p, 2, rng)
        moves.sort(key=lambda m: -pair_score(board, p, m))
        return "block", next((m for m in moves if safe(m)), moves[0])

    forcing = forcing_moves(board, p)
    if forcing:
        # 有好幾種必勝手時，選形成最多威脅的；仍相同就選座標最前面的
        return "force", max(forcing, key=lambda m: len(new_threats(board, p, m)))

    moves = quiet_moves(board, p, rng)
    return "quiet", next((m for m in moves if safe(m)), moves[0])


def search_move(board, p, need, rng):
    """搜尋對手的著手（介面與 bots.bot_move 相同）。"""
    return analyze(board, p, need, rng)[1]
