"""V4.4：先核對立即勝負，再檢查下一手是否能製造兩子擋不完的威脅。"""

from collections import defaultdict
from collections.abc import Iterator
from itertools import combinations

from .bots import cell_score
from .constrained import verify
from .rules import EMPTY, WINDOWS, Board, other

Cell = tuple[int, int]
Pair = tuple[Cell, Cell]
Gaps = list[frozenset[Cell]]


def covers(move: Pair, threats: Gaps) -> bool:
    return all(not gaps.isdisjoint(move) for gaps in threats)


def unstoppable(threats: Gaps) -> bool:
    """第一子必須擋住第一條威脅，剩下的威脅若有共同空點，第二子就能全擋。"""
    if len(threats) < 3:
        return False
    for x in threats[0]:
        rest = [gaps for gaps in threats if x not in gaps]
        if not rest or frozenset.intersection(*rest):
            return False
    return True


class Lines:
    """每個六格視窗只記空點。對手落子後，碰到該點的整個視窗就失效。"""

    def __init__(self, board: Board, p: int):
        self.empty = board.empties()
        self.now: Gaps = []
        self.single = defaultdict(list)
        self.pair = defaultdict(list)
        for window in WINDOWS:
            if any(board.get(x) == other(p) for x in window):
                continue
            gaps = frozenset(x for x in window if board.get(x) == EMPTY)
            if len(gaps) <= 2:
                self.now.append(gaps)
            elif len(gaps) == 3:
                for x in gaps:
                    self.single[x].append(gaps)
            elif len(gaps) == 4:
                for move in combinations(sorted(gaps), 2):
                    self.pair[move].append(gaps)

    def made(self, move: Pair) -> Gaps:
        """新增的威脅。原有的威脅另外處理，不把已被對手擋掉的視窗算進來。"""
        a, b = sorted(move)
        lines = self.single.get(a, []) + self.single.get(b, []) + self.pair.get((a, b), [])
        return [line.difference(move) for line in set(lines)]

    def forks(self) -> Iterator[tuple[Pair, Gaps]]:
        """列出能產生必勝威脅的所有落點組合，尚須確認同時擋住對方的威脅。"""
        candidates = set(combinations(sorted(self.single), 2)) | set(self.pair)
        # 也可能只下一子就製造三條獨立威脅，此時另一子可用來防守。
        for a, lines in self.single.items():
            if unstoppable([line.difference([a]) for line in lines]):
                candidates.update((min(a, b), max(a, b)) for b in self.empty if a != b)
        for move in sorted(candidates):
            made = self.made(move)
            if unstoppable(made):
                yield move, made


def danger(move: Pair, made: Gaps, replies: list[tuple[Pair, Gaps]]) -> Pair | None:
    """對手必須下在我方未占的位置，而且要擋住我方剛製造的每一條威脅。"""
    for reply, threats in replies:
        if not set(move).isdisjoint(reply) or not covers(reply, made):
            continue
        if unstoppable([gaps for gaps in threats if gaps.isdisjoint(move)]):
            return reply
    return None


def plan(board: Board, p: int, proposal: list[Cell]) -> tuple[list[Cell], str | None, list[Cell]]:
    """回傳實際著手、改下原因及原選擇會讓對手下出的必勝手（如有）。"""
    baseline, action = verify(board, p, proposal)
    if len(baseline) == 1 or board.threats(p):
        return baseline, action, []
    enemy = Lines(board, other(p))
    current = (baseline[0], baseline[1])
    if not covers(current, enemy.now):
        # V4.3B 已檢查過是否能全擋。這裡表示兩子已擋不住。
        return baseline, action, []
    own = Lines(board, p)
    made = own.made(current)
    if unstoppable(made):
        return baseline, action, []

    def rank(move: Pair) -> tuple:
        # 同樣安全時，先看對手需要幾子防守，再比較雙方棋形與保留原提案的子數。
        threats = own.made(move)
        pressure = 0 if not threats else 1 if frozenset.intersection(*threats) else 2
        return pressure, sum(values[x] for x in move), len(set(move).intersection(proposal))

    attack = [move for move, _ in own.forks() if covers(move, enemy.now)]
    if attack:
        values = {x: cell_score(board, x, p) for x in own.empty}
        return list(max(attack, key=rank)), "force", []

    replies = list(enemy.forks())
    risk = danger(current, made, replies)
    if risk is None:
        return baseline, action, []
    # 對手原本的四子、五子威脅都必須先擋住，才可以檢查下一手。
    values = {x: cell_score(board, x, p) for x in own.empty}
    candidates = (
        move
        for move in combinations(own.empty, 2)
        if covers(move, enemy.now) and danger(move, own.made(move), replies) is None
    )
    best = max(candidates, key=rank, default=None)
    if best is None:
        return baseline, action, list(risk)
    return list(best), "prevent", list(risk)
