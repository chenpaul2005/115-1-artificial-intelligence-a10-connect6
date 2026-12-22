"""V4.4：只重用完全相同的模型提案，新局面仍交給 V4.2 權重和 V4.3A 解碼器。"""

import json
from hashlib import sha256
from pathlib import Path

from . import make_v42
from .compare_v43 import records
from .constrained import decoder
from .directional import RESULTS
from .eval_v4 import TOKENS, evaluate
from .eval_v43 import ADAPTER, make_player, question
from .make_v31 import read
from .paths import DEV_SET, MODEL_4BIT, TEST_SETS
from .play_llm import OPPONENTS, one_game
from .prompts import parse_prompt
from .puzzles import load_puzzles
from .rules import Board
from .v3_challenge import CHALLENGE

MODE = "V4.4"
OUT = RESULTS / "v44"


def settings(mode: str) -> dict:
    return dict(adapter=ADAPTER, fmt=make_v42.FORMAT, modes=[mode])


def proposal(row: dict) -> dict:
    """只讀取模型生成的內容，不取舊版程式的落點、正解或勝負。"""
    return {k: row[k] for k in ("output", "changes", "forced_line")}


def key(prompt: str) -> str:
    return sha256(prompt.encode()).hexdigest()


def load_proposals() -> dict:
    saved = {}
    for g in records("games", games=40, seed=0, opp=list(OPPONENTS)):
        for t in g["llm"]:
            k = t["prompt_sha256"]
            if saved.setdefault(k, proposal(t)) != proposal(t):
                raise ValueError("相同提示詞的舊版提案不同")
    return saved


def play_games(out: Path = OUT, mode: str = MODE, previous: dict | None = None) -> None:
    from mlx_lm import load

    old = load_proposals() if previous is None else previous
    log = []
    predict = None
    scratch = out / "turns.json"
    cache = json.loads(scratch.read_text()) if scratch.exists() else {}

    def play(item: dict) -> dict:
        pair = [item["opp"], item["game"]]
        if cache.get("pair") != pair:
            cache.clear()
            cache.update(pair=pair, answers={})
        answers = cache["answers"]

        def generate(prompt: str, b: Board, need: int) -> dict:
            nonlocal predict
            k = key(prompt)
            if k in old:
                return {"source": "v43", **old[k], "prompt_sha256": k}
            if k not in answers:
                if predict is None:
                    model, tok = load(MODEL_4BIT, adapter_path=str(ADAPTER))
                    predict = decoder(model, tok, TOKENS)
                answers[k] = predict(prompt, b, need)
                tmp = scratch.with_suffix(".tmp")
                tmp.write_text(json.dumps(cache, ensure_ascii=False))
                tmp.replace(scratch)
            return answers[k] | {"source": out.name, "prompt_sha256": k}

        player = make_player(generate, mode, log)
        return one_game(player, log, *pair, seed=0) | {"mode": mode}

    items = [dict(opp=opp, game=i) for i in range(40) for opp in OPPONENTS]
    evaluate(
        out / "games.jsonl", items, play, games=40, seed=0, opp=list(OPPONENTS), **settings(mode)
    )
    scratch.unlink(missing_ok=True)


def puzzles(stem: str, path: str, out: Path = OUT, mode: str = MODE) -> None:
    fixed = stem.startswith("test")
    items = load_puzzles(path) if fixed else read(Path(path))
    saved = {}
    for item, row in zip(items, records(stem, data=path), strict=True):
        if (item["id"], item["type"]) != (row["id"], row["type"]):
            raise ValueError("題序不同")
        if fixed:
            prompt = make_v42.build_prompt(item["board"], item["player"], 2, None)
        else:
            board, _, _ = parse_prompt(item["prompt"])
            prompt = make_v42.extend(item["prompt"], board)
        saved[key(prompt)] = proposal(row)

    def predict(prompt: str, b: Board, need: int) -> dict:
        k = key(prompt)
        return saved[k] | {"prompt_sha256": k, "source": "v43"}

    rows = evaluate(
        out / f"{stem}.jsonl",
        items,
        lambda d: question(d, predict, (mode,)),
        data=path,
        **settings(mode),
    )
    print(stem, sum(r[mode]["solved"] for r in rows), "/", len(rows), flush=True)


def main(out: Path = OUT, mode: str = MODE, previous: dict | None = None) -> None:
    for stem, path in zip(("test_v1", "test_v2"), TEST_SETS, strict=True):
        puzzles(stem, path, out, mode)
    puzzles("dev", DEV_SET, out, mode)
    puzzles("early", str(CHALLENGE), out, mode)
    play_games(out, mode, previous)


if __name__ == "__main__":
    main()
