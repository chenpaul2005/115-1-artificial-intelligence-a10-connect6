"""V4.3A 在生成時限制落子座標。V4.3B 再核對這一手能否直接獲勝或擋住對手。"""

from collections.abc import Callable
from typing import Any

from .puzzles import block_solved, win_solved
from .rules import N, Board, check_legal, name, other, parse_move
from .search import block_moves, pair_score, win_move


class Coordinates:
    """從實際分詞器取得座標編碼。第二個座標的前置空白也屬於編碼的一部分。"""

    def __init__(self, tok: Any):
        def encode(s: str) -> tuple[int, ...]:
            return tuple(tok.encode(s, add_special_tokens=False))

        self.marker = encode("落子：")
        self.line = encode("\n落子：")
        self.eos = set(tok.eos_token_ids)
        cells = [(r, c) for r in range(N) for c in range(N)]
        self.first = {x: encode(name(x)) for x in cells}
        self.second = {x: encode(" " + name(x)) for x in cells}
        self.reserve = (
            len(self.line)
            + max(map(len, self.first.values()))
            + max(map(len, self.second.values()))
            + 1
        )


class LegalSampler:
    """說明沿用貪婪解碼。落子一行只選能接成合法座標的下一個 token。"""

    def __init__(self, vocab: Coordinates, board: Board, need: int, limit: int):
        self.vocab = vocab
        self.empty = board.empties()
        if need not in (1, 2) or len(self.empty) < need or limit < vocab.reserve:
            raise ValueError("落子數、空點或輸出長度不足")
        self.need = need
        self.limit = limit
        self.history = []
        self.changes = []
        self.start = None
        self.append_line = None
        self.done = False

    def allowed(self, prefix: tuple[int, ...]) -> set[int]:
        """例如 A1 既可結束，也可能接成 A10。兩個分支都要保留。"""
        allowed = set()
        for first in self.empty:
            code = self.vocab.first[first]
            if len(prefix) < len(code):
                if code[: len(prefix)] == prefix:
                    allowed.add(code[len(prefix)])
                continue
            if prefix[: len(code)] != code:
                continue
            rest = prefix[len(code) :]
            if self.need == 1:
                if not rest:
                    allowed.update(self.vocab.eos)
                continue
            for second in self.empty:
                if second == first:
                    continue
                tail = self.vocab.second[second]
                if tail == rest:
                    allowed.update(self.vocab.eos)
                elif tail[: len(rest)] == rest:
                    allowed.add(tail[len(rest)])
        if not allowed:
            raise ValueError("座標前綴無法構成合法著手")
        return allowed

    def choose(self, raw: int, best: Callable[[set[int]], int]) -> int:
        """提前結束或用完說明額度時補上格式，仍由模型選擇兩個座標。"""
        v, n = self.vocab, len(self.history)
        if self.done:
            return min(v.eos)
        if self.start is None and tuple(self.history[-len(v.marker) :]) == v.marker:
            self.start = n
        if self.append_line is not None and n == self.append_line + len(v.line):
            self.start = n
        token = raw
        if self.start is not None:
            choices = self.allowed(tuple(self.history[self.start :]))
            if token not in choices:
                token = best(choices)
        elif self.append_line is not None or raw in v.eos or n >= self.limit - v.reserve:
            if self.append_line is None:
                self.append_line = n
            token = v.line[n - self.append_line]
        if raw != token:
            self.changes.append([n, raw, token])
        self.history.append(token)
        self.done = token in v.eos
        return token

    def __call__(self, logprobs: Any) -> Any:
        import mlx.core as mx

        def best(choices: set[int]) -> int:
            ids = sorted(choices)
            values = logprobs[0, mx.array(ids)]
            return ids[mx.argmax(values).item()]

        raw = mx.argmax(logprobs, axis=-1).item()
        return mx.array([self.choose(raw, best)], dtype=mx.uint32)


def decoder(model: Any, tok: Any, limit: int) -> Callable:
    from mlx_lm import generate

    vocab = Coordinates(tok)

    def predict(prompt: str, board: Board, need: int) -> dict:
        sampler = LegalSampler(vocab, board, need, limit)
        text = generate(model, tok, prompt, max_tokens=limit, sampler=sampler)
        err = check_legal(board, parse_move(text), need)
        if err or not sampler.done:
            raise ValueError(f"限制解碼失敗：{err}，回答：{text}")
        return {"output": text, "changes": sampler.changes, "forced_line": sampler.append_line}

    return predict


def verify(board: Board, p: int, cells: list) -> tuple[list, str | None]:
    """只處理眼前能贏或能完整防守的局面。其他局面沿用 A 的選擇。"""
    err = check_legal(board, cells, board.stones_this_turn())
    if err:
        raise ValueError(err)
    if len(cells) == 1:
        return cells, None
    if board.threats(p):
        if win_solved(board, p, cells):
            return cells, None
        return win_move(board, p), "win"
    threats = board.threats(other(p))
    if not threats or block_solved(board, p, cells):
        return cells, None
    options = block_moves(board, p)
    if not options:
        return cells, None
    # 一子就能全擋時，另一子也可採用模型選的空點。
    for x in threats[0]:
        if not board.get(x) and all(x in w for w in threats):
            options.extend([x, y] for y in cells if y != x)

    def rank(move: list) -> tuple:
        return len(set(move).intersection(cells)), pair_score(board, p, move)

    return max(options, key=rank), "block"
