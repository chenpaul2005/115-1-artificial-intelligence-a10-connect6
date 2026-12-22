"""重新計分並比較三個同樣訓練 2,000 步的模型。每個統計值為 [次數, 總數]。"""

import json
from pathlib import Path

from .eval_dev import judge
from .eval_general import is_correct
from .make_v31 import read
from .paths import DEV_SET, GENERAL_SET, MODEL_4BIT, TEST_SETS
from .play_llm import OPPONENTS, one_game, repair, situation
from .puzzles import block_solved, is_solved, load_puzzles, win_solved
from .rules import Board, check_legal, name, other, parse_move
from .search import line_of, min_block
from .v3_challenge import CHALLENGE

RESULTS = Path("results/connect6")
MODELS = ("list_v2scan_2000", "list_v3scan_2000", "list_v31scan_2000")


def predictions(model: str, stem: str, **settings) -> list[dict]:
    """確認載入同一個基礎模型、指定的 adapter 與相同推論設定。"""
    folder = Path("results/general") if stem == model else RESULTS
    with (folder / f"{stem}.log").open() as log:
        config = json.loads(log.readline().removeprefix("settings: ").replace("~", str(Path.home())))
    assert config["model"] == MODEL_4BIT and config["adapter_path"] == f"models/adapters/{model}"
    assert config["max_tokens"] == 300 and all(config[k] == v for k, v in settings.items())
    return read(folder / f"{stem}.jsonl")


def count(rows: list[dict], field: str) -> list[int]:
    return [sum(bool(r[field]) for r in rows), len(rows)]


def questions(model: str, fmt: str = "list", include_early: bool = True) -> dict:
    stats = {}
    for prefix, path in (("dev", Path(DEV_SET)), ("early_v3", CHALLENGE)):
        if prefix == "early_v3" and not include_early:
            continue
        rows = predictions(model, f"{prefix}_{model}", data=str(path))
        for d, r in zip(read(path), rows, strict=True):
            assert all(d[k] == r[k] for k in ("id", "type", "kind"))
            cells, err, ok, scan = judge(d, r["output"])
            assert list(map(name, cells)) == r["move"]
            assert (err, ok, scan) == (r["illegal"], r["solved"], r["scan_ok"])
        for field in ("solved", "illegal", "scan_ok"):
            stats[f"{prefix}_{field}"] = count(rows, field)
        stats[f"{prefix}_tactical"] = count([r for r in rows if r["kind"] != "quiet"], "solved")
        for kind in sorted({r["type"] for r in rows}):
            part = [r for r in rows if r["type"] == kind]
            stats[f"{prefix}_{kind}"] = count(part, "solved")
            if prefix == "early_v3":
                stats[f"{prefix}_{kind}_illegal"] = count(part, "illegal")
                stats[f"{prefix}_{kind}_scan"] = count(part, "scan_ok")
    tests = []
    for suffix, path in zip(("all", "v2"), TEST_SETS, strict=True):
        rows = predictions(model, f"{model}_{suffix}", test=path, fmt=fmt, subset="all")
        for d, r in zip(load_puzzles(path), rows, strict=True):
            assert d["id"] == r["id"] and d["type"] == r["type"]
            cells = parse_move(r["output"])
            err = check_legal(d["board"], cells, 2)
            assert err == r["illegal"] and list(map(name, cells)) == r["move"]
            assert r["solved"] == (err is None and is_solved(d, cells))
        tests.extend(rows)
    for kind in sorted({r["type"] for r in tests}):
        stats[f"test_{kind}"] = count([r for r in tests if r["type"] == kind], "solved")
    stats["test_total"] = count(tests, "solved")
    stats["test_illegal"] = count(tests, "illegal")
    general = predictions(model, model, questions=GENERAL_SET)
    for q, r in zip(read(Path(GENERAL_SET)), general, strict=True):
        assert r["id"] == q["id"] and r["correct"] == is_correct(r["output"], q["answers"])
    stats["general"] = count(general, "correct")
    return stats


def replay(game: dict) -> None:
    """用原本回答重播整盤棋，核對開局、程式補下的棋子、對手著手與勝負。"""
    moves = iter(game["llm"])
    clean = True

    def player(board: Board, p: int, need: int, last, rng) -> list:
        nonlocal clean
        m = next(moves)
        cells = parse_move(m["output"])
        err = check_legal(board, cells, need)
        assert list(map(name, cells)) == m["move"] and err == m["illegal"]
        played = repair(board, p, need, cells, rng) if err else cells
        assert list(map(name, played)) == m["played"]
        kind = situation(board, p)
        assert m["kind"] == kind
        m["clean"] = clean  # 本手之前還沒有程式代下
        clean = clean and err is None
        if kind != "other":
            solve = win_solved if kind == "win" else block_solved
            assert m["good"] == (err is None and solve(board, p, cells))
        if kind == "block":
            threats = board.threats(other(p))
            m["blockable"] = min_block(board, threats) <= 2
            directions = {line_of(w)[0] for w in threats}
            m["early_diag"] = (
                board.count(1) + board.count(2) <= 15
                and len(directions) == 1
                and all(next(iter(directions)))
            )
        return played

    result = one_game(player, [], game["opp"], game["game"], seed=0)
    assert next(moves, None) is None
    assert all(game[k] == result[k] for k in ("color", "moves", "turns", "result"))


def games(model: str, recorded: int = 40) -> dict:
    """每種對手只比較相同的前 40 盤，無論原本評測了幾盤。"""
    rows = predictions(model, f"games_{model}", games=recorded, seed=0, opp=list(OPPONENTS))
    rows = [row for row in rows if row["game"] < 40]
    stats = {}
    for opp in OPPONENTS:
        part = [g for g in rows if g["opp"] == opp]
        assert sorted(g["game"] for g in part) == list(range(40))
        for g in part:
            replay(g)
        wins = [g for g in part if g["result"] == "win"]
        strict = [g for g in wins if not any(m["illegal"] for m in g["llm"])]
        stats[f"{opp}_assisted"] = [len(wins), len(part)]
        stats[f"{opp}_strict"] = [len(strict), len(part)]
        moves = [m for g in part for m in g["llm"]]
        stats[f"{opp}_illegal"] = count(moves, "illegal")
        stats[f"{opp}_block"] = count([m for m in moves if m["kind"] == "block"], "good")

    moves = [m for g in rows if g["opp"] != "random" for m in g["llm"]]
    for prefix, turns in (
        ("nonrandom", moves),
        ("before_repair", [m for m in moves if m["clean"]]),
    ):
        blocks = [m for m in turns if m.get("blockable")]
        stats[f"{prefix}_illegal"] = count(turns, "illegal")
        stats[f"{prefix}_blockable"] = count(blocks, "good")
        stats[f"{prefix}_early_diagonal"] = count([m for m in blocks if m["early_diag"]], "good")
    return stats


def main() -> None:
    scores = {m: questions(m) | games(m) for m in MODELS}
    for metric in scores[MODELS[0]]:
        print(metric, *(scores[m][metric] for m in MODELS))
    out = RESULTS / "comparison_v31_2000.json"
    out.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
