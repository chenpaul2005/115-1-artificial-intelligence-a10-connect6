"""V4.5：延續 V4.4 的攻防檢查，再比較先手、反擊與連續威脅。"""

from collections import Counter
from itertools import combinations

from .lookahead import Cell, Gaps, Lines, Pair, covers, danger, unstoppable
from .rules import Board, EMPTY, WINDOWS, other


def pressure(threats: Gaps) -> int:
    """要花幾子才能擋住？本函式只在已排除必勝手之後用來評分。"""
    if not threats:
        return 0
    return 1 if frozenset.intersection(*threats) else 2


def defenses(threats: Gaps) -> list[Pair]:
    """限一子擋不完的局面。第一子擋第一條，第二子須擋其餘每一條。"""
    pairs = set()
    for a in threats[0]:
        remaining = [t for t in threats if a not in t]
        for b in frozenset.intersection(*remaining):
            pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def shape(board: Board, p: int) -> tuple[Counter, Counter]:
    """計算連線發展分數。兩子在同一視窗時，修正重複計分與新增連線的分數。"""
    values = Counter()
    bonus = Counter()
    q = other(p)
    attack = (0, 1, 8, 52, 110, 122)
    block = (0, 1, 7, 45, 50, 50)
    for window in WINDOWS:
        stones = [board.get(x) for x in window]
        a, b = stones.count(p), stones.count(q)
        if a and b:
            continue
        gaps = [x for x, v in zip(window, stones) if v == EMPTY]
        if b:
            gain, extra = block[b], -block[b]
        else:
            gain = attack[a + 1] - attack[a]
            extra = attack[a + 2] - attack[a + 1] - gain
        for x in gaps:
            values[x] += gain
        for pair in combinations(sorted(gaps), 2):
            bonus[pair] += extra
    return values, bonus


def candidates(own: Lines, enemy: Lines, top: list[Cell]) -> set[Pair]:
    """防守時列舉全擋下法。一般局面納入發展點、可成威脅的落點與原提案。"""
    if enemy.now:
        common = frozenset.intersection(*enemy.now)
        if not common:
            return set(defenses(enemy.now))
        points = set.union(*(set(t) for t in enemy.now))
        pairs = {m for m in combinations(sorted(points), 2) if covers(m, enemy.now)}
        pairs.update((min(x, y), max(x, y)) for x in common for y in own.empty if x != y)
        return pairs
    points = sorted(set(top) | set(own.single))
    return set(combinations(points, 2)) | set(own.pair)


def follow_up(board: Board, p: int, move: Pair, threats: Gaps, enemy: Lines) -> tuple[int, int]:
    """檢查需要兩子防守的攻勢。逐一考慮對方所有全擋下法，取最不利的延續。"""
    after = board.copy()
    for x in move:
        after.put(x, p)
    future = Lines(after, p)
    forks = list(future.forks())
    # 下一回合若無必勝手，也比較是否還有能逼對手再用兩子防守的下法。
    pairs = set(future.pair) | set(combinations(sorted(future.single), 2))
    doubles = [(m, t) for m in sorted(pairs) if pressure(t := future.made(m)) == 2]
    worst = (3, 0)
    for reply in defenses(threats):
        counter = [t for t in enemy.made(reply) if t.isdisjoint(move)]
        if danger(reply, counter, forks):
            continue
        count = 0
        for pair, made in doubles:
            if set(pair).isdisjoint(reply) and covers(pair, counter):
                available = [t for t in made if t.isdisjoint(reply)]
                if pressure(available) == 2:
                    count += 1
                    if count == 4:
                        break
        worst = min(worst, (2 if count else -pressure(counter), count))
    return worst


def choose(
    board: Board, p: int, baseline: list[Cell], proposal: list[Cell]
) -> tuple[list[Cell], str | None]:
    """只在 V4.4 仍有選擇時比較安全著手。原著手接近最佳分數時保留模型的選擇。"""
    if len(baseline) == 1 or board.threats(p):
        return baseline, None
    enemy = Lines(board, other(p))
    initial = tuple(sorted(baseline))
    if not covers(initial, enemy.now):
        return baseline, None
    own = Lines(board, p)
    if unstoppable(own.made(initial)):
        return baseline, None
    forks = list(enemy.forks())
    if danger(initial, own.made(initial), forks):
        # V4.4 已經窮舉，沒有安全解。
        return baseline, None
    values, bonus = shape(board, p)
    top = sorted(own.empty, key=lambda x: -values[x])[:14]
    pool = candidates(own, enemy, top + proposal + baseline)
    choices = []
    for m in sorted(pool):
        threats = own.made(m)
        if danger(m, threats, forks):
            continue
        a, b = m
        score = values[a] + values[b] + bonus[m] + 12 * len(set(m).intersection(proposal))
        choices.append((pressure(threats), score, m))
    choices.sort(reverse=True)
    best = None
    chosen = initial
    reason = None
    for cost, score, m in choices[:12]:
        if cost == 2:
            future, options = follow_up(board, p, m, own.made(m), enemy)
        else:
            future, options = 0, 0
        rank = (future == 3, cost, future, options, score, m == initial)
        if best is None or rank > best:
            best, chosen = rank, m
            reason = (
                "chain"
                if future == 3
                else "counter"
                if enemy.now and cost
                else "attack"
                if cost
                else "develop"
            )
        if future == 3:
            break
    if chosen == initial:
        return baseline, None
    return list(chosen), reason
