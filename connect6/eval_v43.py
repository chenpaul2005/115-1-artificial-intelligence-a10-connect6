"""V4.3：同一份 V4.2 權重，A 限制座標，B 額外核對即時勝負。"""

import json
import time
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from . import make_v42
from .constrained import decoder, verify
from .directional import RESULTS
from .eval_dev import judge
from .eval_v4 import TOKENS, evaluate
from .make_v31 import read
from .paths import DEV_SET, MODEL_4BIT, TEST_SETS
from .play_llm import OPPONENTS, one_game, situation
from .prompts import parse_prompt
from .puzzles import block_solved, is_solved, load_puzzles, win_solved
from .rules import Board, check_legal, name, parse_move
from .v3_challenge import CHALLENGE

OUT = RESULTS / "v43"
ADAPTER = make_v42.ADAPTER
MODES = ("A", "B")


def decision(board: Board, p: int, proposal: dict, mode: str) -> dict:
    """保留原始說明和限制解碼後的著手，另記實際下法與程式介入的原因。"""
    # V5 只換權重。兩種模式都沿用既有的解碼與落子規則。
    mode = {"V5": "A", "V5-assisted": "V4.5"}.get(mode, mode)
    cells = parse_move(proposal["output"])
    if mode not in (*MODES, "V4.4", "V4.5") or check_legal(board, cells, board.stones_this_turn()):
        raise ValueError("模式不符或限制解碼產生違規著手")
    played, action = verify(board, p, cells) if mode != "A" else (cells, None)
    extra = {}
    if mode in ("V4.4", "V4.5"):
        from .lookahead import plan

        extra = {"immediate": list(map(name, played)), "immediate_override": action}
        played, action, risk = plan(board, p, cells)
        extra["risk"] = list(map(name, risk))
    if mode == "V4.5":
        from .initiative import choose

        extra.update(v44=list(map(name, played)), v44_override=action)
        played, reason = choose(board, p, played, cells)
        if reason:
            action = reason if set(played) != set(cells) else None
    if check_legal(board, played, board.stones_this_turn()):
        raise ValueError("規則檢查後的著手違規")
    return {
        **extra,
        "proposal": list(map(name, cells)),
        "move": list(map(name, played)),
        "override": action,
    }


def question(item: dict, predict: Callable, modes: tuple = MODES) -> dict:
    if "board" in item:
        board, p = item["board"], item["player"]
        prompt = make_v42.build_prompt(board, p, 2, None)
    else:
        board, p, _ = parse_prompt(item["prompt"])
        prompt = make_v42.extend(item["prompt"], board)
    start = time.monotonic()
    proposal = predict(prompt, board, 2)
    row = dict(id=item["id"], type=item["type"], seconds=round(time.monotonic() - start, 2))
    for mode in modes:
        result = decision(board, p, proposal, mode)
        text = "落子：" + " ".join(result["move"])
        if "board" in item:
            solved = is_solved(item, parse_move(text))
        else:
            _, err, solved, _ = judge(item, text)
            assert err is None
        row[mode] = result | {"solved": solved}
    return row | proposal


def make_player(predict: Callable, mode: str, log: list) -> Callable:
    """只把目前的棋盤與上一手傳入模型。模式 B 在模型作答後才看是否需要改下。"""

    def player(board: Board, p: int, need: int, last: list, rng) -> list:
        start = time.monotonic()
        proposal = predict(make_v42.build_prompt(board, p, need, last), board, need)
        result = decision(board, p, proposal, mode)
        played = parse_move("落子：" + " ".join(result["move"]))
        kind = situation(board, p)
        good = None
        if kind != "other":
            good = (win_solved if kind == "win" else block_solved)(board, p, played)
        log.append(
            proposal
            | result
            | dict(kind=kind, good=good, seconds=round(time.monotonic() - start, 2))
        )
        return played

    return player


def play_pairs(predict: Callable, settings: dict, root: Path = OUT) -> None:
    """逐手存下目前開局的推論，相同提示詞共用同一份回答。兩模式分開走完棋局。"""
    scratch = root / "turns.json"
    cache = json.loads(scratch.read_text()) if scratch.exists() else {}
    items = [
        dict(id=f"{opp}-{g}-{mode}", opp=opp, game=g, mode=mode)
        for g in range(40)
        for opp in OPPONENTS
        for mode in settings["modes"]
    ]

    def play(item: dict) -> dict:
        pair = [item["opp"], item["game"]]
        if cache.get("pair") != pair:
            cache.clear()
            cache.update(pair=pair, answers={})
        answers = cache["answers"]

        def cached(prompt: str, board: Board, need: int) -> dict:
            key = sha256(prompt.encode()).hexdigest()
            reused = key in answers
            if not reused:
                answers[key] = predict(prompt, board, need)
                tmp = scratch.with_suffix(".tmp")
                tmp.write_text(json.dumps(cache, ensure_ascii=False))
                tmp.replace(scratch)
            return answers[key] | {"reused": reused, "prompt_sha256": key}

        log = []
        player = make_player(cached, item["mode"], log)
        return item | one_game(player, log, *pair, seed=0)

    evaluate(root / "games.jsonl", items, play, **settings, games=40, seed=0, opp=list(OPPONENTS))
    scratch.unlink(missing_ok=True)


def main() -> None:
    from mlx_lm import load

    model, tok = load(MODEL_4BIT, adapter_path=str(ADAPTER))
    predict = decoder(model, tok, TOKENS)
    settings = dict(adapter=ADAPTER, fmt=make_v42.FORMAT, modes=list(MODES))

    def run(name: str, data: list, source: str) -> None:
        rows = evaluate(
            OUT / f"{name}.jsonl",
            data,
            lambda item: question(item, predict),
            data=source,
            **settings,
        )
        print(name, {m: sum(r[m]["solved"] for r in rows) for m in MODES}, flush=True)

    for label, path in zip(("test_v1", "test_v2"), TEST_SETS, strict=True):
        run(label, load_puzzles(path), path)
    play_pairs(predict, settings)
    for label, path in (("dev", Path(DEV_SET)), ("early", CHALLENGE)):
        run(label, read(path), str(path))


if __name__ == "__main__":
    main()
