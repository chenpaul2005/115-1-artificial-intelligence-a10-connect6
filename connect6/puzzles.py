"""戰術題：出題、判斷是否解出、存檔與讀檔。

五種題型（都是「這一手下 2 子」）：
- win（一步取勝）：自己有一條 6 格線上已有 4 子、2 格空，補滿就連成六子。
- block（必須防守）：對手有連續 4 子的威脅，要用 2 子擋住所有威脅。
- block2（兩條威脅）：對手在兩條不同的線上各有威脅，必須一條擋 1 子。
- race（攻守並存）：雙方都有威脅，但輪到自己，正解是直接取勝而不是防守。
  用來檢查模型有沒有把敵我的棋子搞混。
- force（必勝手）：雙方都沒有威脅，但自己下 2 子可以同時形成好幾個威脅，
  對手 2 子擋不完，下一回合必勝。

前兩種是 test_v1 使用的題型，後三種是階段 2 新增的（test_v2）。
判斷對錯時不比對單一標準答案：只要下完之後符合題型的目標就算解出。
"""

import json

from .rules import BLACK, DIRS, EMPTY, FROM_SYM, SYM, WHITE, Board, N, other
from .search import forcing_moves, is_forcing, line_of, min_block

TYPES = ("win", "block", "block2", "race", "force")


def _random_line(rng):
    """隨機選一條離邊界至少 2 格的 6 格線。"""
    while True:
        r, c = rng.randrange(N), rng.randrange(N)
        dr, dc = rng.choice(DIRS)
        cells = [(r + dr * i, c + dc * i) for i in range(6)]
        if all(2 <= x[0] < N - 2 and 2 <= x[1] < N - 2 for x in cells):
            return cells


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
        # 另外隨機補一些無關的棋子，讓局面像實際對局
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
        if not (_fill_safe(b, q, filler, rng, avoid) and _fill_safe(b, p, filler + 3, rng, avoid)):
            continue
        if b.count(p) != b.count(q) - 1:  # 輪到 p 時，p 比對方少 1 子
            continue
        if b.threats(p) or not b.threats(q):
            continue
        if not block_solutions_exist(b, p):
            continue
        return {"type": "block", "board": b, "player": p}


def threat_lines(board, p):
    """p 的威脅分布在哪幾條線上。"""
    return {line_of(w) for w in board.threats(p)}


def make_block2_puzzle(rng, filler=6):
    """輪到 p 下，對手 q 在兩條線上各有威脅：兩條線各擋 1 子才擋得住。"""
    while True:
        b = Board()
        p = rng.choice([BLACK, WHITE])
        q = other(p)
        lines = [_random_line(rng), _random_line(rng)]
        if set(lines[0]) & set(lines[1]):
            continue
        for line in lines:
            for x in rng.sample(line, 4):  # 4 子不一定連續，例如 XX.XX.
                b.put(x, q)
        avoid = set(lines[0]) | set(lines[1])
        if not (_fill_safe(b, q, filler, rng, avoid) and _fill_safe(b, p, filler + 7, rng, avoid)):
            continue
        if b.count(p) != b.count(q) - 1 or b.threats(p):
            continue
        # 兩條線都有威脅，而且剛好需要 2 子才能全部擋住
        if len(threat_lines(b, q)) != 2 or min_block(b, b.threats(q)) != 2:
            continue
        return {"type": "block2", "board": b, "player": p}


def make_race_puzzle(rng, filler=9):
    """輪到 p 下，雙方都有四子威脅：p 應該直接補滿自己的線獲勝。"""
    while True:
        b = Board()
        p = rng.choice([BLACK, WHITE])
        q = other(p)
        mine, theirs = _random_line(rng), _random_line(rng)
        if set(mine) & set(theirs):
            continue
        for x in rng.sample(mine, 4):
            b.put(x, p)
        start = rng.randrange(0, 3)
        for x in theirs[start : start + 4]:
            b.put(x, q)
        avoid = set(mine) | set(theirs)
        if not (_fill_safe(b, q, filler + 1, rng, avoid) and _fill_safe(b, p, filler, rng, avoid)):
            continue
        if b.count(p) != b.count(q) - 1:
            continue
        if not (b.threats(p) and b.threats(q)):
            continue
        return {"type": "race", "board": b, "player": p}


def make_force_puzzle(rng, filler=7):
    """輪到 p 下，雙方都沒有威脅，但 p 有必勝手（下完之後對手 2 子擋不完）。"""
    while True:
        b = Board()
        p = rng.choice([BLACK, WHITE])
        q = other(p)
        lines = [_random_line(rng), _random_line(rng)]
        if set(lines[0]) & set(lines[1]):
            continue
        for line in lines:
            for x in rng.sample(line, 3):  # 兩條線各 3 子，各補 1 子就同時有兩個四
                b.put(x, p)
        avoid = set(lines[0]) | set(lines[1])
        if not (_fill_safe(b, q, filler + 7, rng, avoid) and _fill_safe(b, p, filler, rng, avoid)):
            continue
        if b.count(p) != b.count(q) - 1:
            continue
        if b.threats(p) or b.threats(q):
            continue
        if not forcing_moves(b, p, first=True):
            continue
        return {"type": "force", "board": b, "player": p}


MAKERS = {
    "win": make_win_puzzle,
    "block": make_block_puzzle,
    "block2": make_block2_puzzle,
    "race": make_race_puzzle,
    "force": make_force_puzzle,
}


def win_solved(board, p, cells):
    """p 下了 cells 之後是否連成六子。"""
    b = board.copy()
    for x in cells:
        b.put(x, p)
    return b.has_six(p)


def block_solved(board, p, cells):
    """p 下了 cells 之後，對手是否已經沒有下一手就能獲勝的威脅。"""
    b = board.copy()
    for x in cells:
        b.put(x, p)
    return not b.threats(other(p))


def is_solved(puzzle, cells):
    """依題型判斷 cells 是否解出這一題（cells 必須已通過合法性檢查）。

    win、race：下完連成六子。block、block2：下完對手沒有威脅。
    force：下完之後的威脅，對手 2 子擋不完。
    """
    check = {
        "win": win_solved,
        "race": win_solved,
        "block": block_solved,
        "block2": block_solved,
        "force": is_forcing,
    }[puzzle["type"]]
    return check(puzzle["board"], puzzle["player"], cells)


def block_solutions_exist(board, p):
    """防守題是否有解：是否存在 2 個點能擋住對手所有威脅。"""
    q = other(p)
    cand = sorted({x for w in board.threats(q) for x in w if board.get(x) == EMPTY})
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            if block_solved(board, p, [cand[i], cand[j]]):
                return True
    return False


def random_solve_rate(puzzle, rng, samples=3000):
    """隨機下 2 子解出這一題的機率（抽樣估計），作為對照。"""
    empt = puzzle["board"].empties()
    hits = sum(is_solved(puzzle, rng.sample(empt, 2)) for _ in range(samples))
    return hits / samples


# ---------- 存檔、讀檔、重複檢查 ----------


def puzzle_key(puzzle):
    """代表一題的字串：題型＋輪到誰＋整個棋盤。兩題的 key 相同就是同一題。"""
    return puzzle["type"] + SYM[puzzle["player"]] + "".join(puzzle["board"].to_rows())


def position_key(puzzle):
    """只看局面（輪到誰＋整個棋盤），不看題型。新資料用它來避免重複。"""
    return SYM[puzzle["player"]] + "".join(puzzle["board"].to_rows())


def to_dict(puzzle, **extra):
    """把一題轉成可以存成 JSON 的字典（player 以 X／O 表示）。"""
    return extra | {
        "type": puzzle["type"],
        "player": SYM[puzzle["player"]],
        "rows": puzzle["board"].to_rows(),
    }


def from_dict(d):
    """從 to_dict() 的格式還原一題，其餘欄位（id、source 等）原樣保留。"""
    extra = {k: v for k, v in d.items() if k not in ("type", "player", "rows")}
    return extra | {
        "type": d["type"],
        "player": FROM_SYM[d["player"]],
        "board": Board.from_rows(d["rows"]),
    }


def save_puzzles(path, dicts):
    with open(path, "w") as f:
        for d in dicts:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_puzzles(path):
    with open(path) as f:
        return [from_dict(json.loads(line)) for line in f]
