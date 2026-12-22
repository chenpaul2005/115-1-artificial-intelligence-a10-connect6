"""V5：同一份新權重分別自行選點和使用 V4.5 搜尋，另在相同局面測量提案改進幅度。"""

from collections.abc import Callable, Iterator
from pathlib import Path

from . import eval_v45, make_v42
from .check_data import cells_in
from .eval_v4 import TOKENS, answer, evaluate
from .eval_v43 import decision, decoder, play_pairs, question
from .eval_v44 import key, proposal
from .make_v3 import play_turn
from .make_v31 import read
from .make_v5 import ADAPTER, OUT
from .paths import DEV_SET, GENERAL_SET, MODEL_4BIT, TEST_SETS
from .puzzles import load_puzzles
from .rules import BLACK, WHITE, Board
from .v3_challenge import CHALLENGE

MODEL, HYBRID = MODES = ("V5", "V5-assisted")
SETTINGS = dict(adapter=ADAPTER, fmt=make_v42.FORMAT, modes=list(MODES))


def positions() -> Iterator[tuple]:
    """只還原舊棋譜中輪到 V4.5 的局面；不把著手或勝負傳給模型。"""
    for g in read(eval_v45.OUT / "games.jsonl"):
        us = BLACK if g["color"] == "black" else WHITE
        b = Board()
        last = None
        turns = iter(g["llm"])
        for i, names in enumerate(g["moves"]):
            if i >= 2 and b.to_move() == us:
                turn = next(turns)
                assert turn["move"] == names
                prompt = make_v42.build_prompt(b, us, 2, last)
                assert key(prompt) == turn["prompt_sha256"]
                yield f"{g['opp']}-{g['game']}-{i}", b.copy(), us, prompt, turn
            last = cells_in(" ".join(names))
            play_turn(b, last)
        assert next(turns, None) is None


def same_boards(predict: Callable) -> None:
    cache = {}
    for game in read(OUT / "games.jsonl"):
        for t in game["llm"]:
            k = t["prompt_sha256"]
            assert cache.setdefault(k, proposal(t)) == proposal(t)
    items = [dict(id=i, b=b, p=p, prompt=prompt) for i, b, p, prompt, _ in positions()]

    def run(item: dict) -> dict:
        b, p, prompt = item["b"], item["p"], item["prompt"]
        k = key(prompt)
        reused = k in cache
        pred = cache[k] if reused else predict(prompt, b, 2)
        return (
            dict(id=item["id"], prompt_sha256=k, reused=reused)
            | pred
            | {mode: decision(b, p, pred, mode) for mode in MODES}
        )

    evaluate(
        OUT / "positions.jsonl", items, run, data=str(eval_v45.OUT / "games.jsonl"), **SETTINGS
    )


def main() -> None:
    from mlx_lm import generate, load

    model, tok = load(MODEL_4BIT, adapter_path=str(ADAPTER))
    predict = decoder(model, tok, TOKENS)
    for stem, path in zip(
        ("test_v1", "test_v2", "dev", "early"), (*TEST_SETS, DEV_SET, CHALLENGE), strict=True
    ):
        items = load_puzzles(path) if stem.startswith("test") else read(Path(path))
        rows = evaluate(
            OUT / f"{stem}.jsonl",
            items,
            lambda d: question(d, predict, MODES),
            data=str(path),
            **SETTINGS,
        )
        print(stem, {m: sum(r[m]["solved"] for r in rows) for m in MODES}, flush=True)
    play_pairs(predict, SETTINGS, OUT)
    same_boards(predict)
    evaluate(
        OUT / "general.jsonl",
        read(Path(GENERAL_SET)),
        lambda d: answer(d, lambda prompt: generate(model, tok, prompt, max_tokens=TOKENS)),
        questions=GENERAL_SET,
        adapter=ADAPTER,
    )


if __name__ == "__main__":
    main()
