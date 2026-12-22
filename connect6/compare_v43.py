"""重算 V4.2、V4.3A、V4.3B 的成績。B 的勝場屬於混合系統，另外統計程式介入次數。"""

import json
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from . import make_v42
from .check_data import cells_in
from .compare_v42 import pressure, score
from .constrained import verify
from .directional import RESULTS
from .eval_dev import judge
from .eval_v43 import ADAPTER, MODES, OUT, TOKENS
from .make_v31 import read
from .paths import DEV_SET, MODEL_4BIT, TEST_SETS
from .play_llm import OPPONENTS, one_game, situation
from .prompts import parse_prompt
from .puzzles import block_solved, is_solved, load_puzzles, win_solved
from .rules import Board, check_legal, name, other, parse_move
from .search import min_block
from .v3_challenge import CHALLENGE


def records(
    stem: str, *, root: Path = OUT, modes: tuple = MODES, adapter: Path = ADAPTER, **kwargs
) -> list[dict]:
    path = root / f"{stem}.jsonl"
    settings = json.loads(path.with_suffix(".log").read_text().removeprefix("settings: ").replace("~", str(Path.home())))
    assert settings == dict(
        model=MODEL_4BIT,
        adapter_path=str(adapter),
        max_tokens=TOKENS,
        out=str(path),
        fmt=make_v42.FORMAT,
        modes=list(modes),
        **kwargs,
    )
    return read(path)


def audit(b: Board, p: int, output: str, record: dict, mode: str) -> list:
    """根據棋盤核對原提案與實際落點，再獨立判定需要程式改下的時機。"""
    raw = parse_move(output)
    cells = cells_in(" ".join(record["move"]))
    for pair, field in ((raw, "proposal"), (cells, "move")):
        assert list(map(name, pair)) == record[field]
        assert check_legal(b, pair, 2) is None
    action = None
    if mode == "B":
        assert (cells, record["override"]) == verify(b, p, raw)
        if b.threats(p):
            assert win_solved(b, p, cells)
            if not win_solved(b, p, raw):
                action = "win"
        elif min_block(b, b.threats(other(p))) in (1, 2):
            assert block_solved(b, p, cells)
            if not block_solved(b, p, raw):
                action = "block"
    assert record["override"] == action
    assert (raw != cells) == bool(action)
    return cells


def questions(
    root: Path = OUT, modes: tuple = MODES, check: Callable = audit, adapter: Path = ADAPTER
) -> dict:
    totals = {mode: Counter() for mode in modes}
    sizes = Counter()
    for stem, path in zip(
        ("test_v1", "test_v2", "dev", "early"), (*TEST_SETS, DEV_SET, CHALLENGE), strict=True
    ):
        test = stem.startswith("test")
        items = load_puzzles(path) if test else read(Path(path))
        rows = records(stem, root=root, modes=modes, data=str(path), adapter=adapter)
        for item, row in zip(items, rows, strict=True):
            assert row["id"] == item["id"] and row["type"] == item["type"]
            if test:
                b, p = item["board"], item["player"]
                metrics = ["test_total", "test_" + item["type"]]
            else:
                b, p, _ = parse_prompt(item["prompt"])
                metrics = ["early_v3_solved" if stem == "early" else "dev_solved"]
                if stem == "dev" and item["kind"] != "quiet":
                    metrics.append("dev_tactical")
            label = "test" if test else stem
            sizes.update(metrics + [label + "_masked", label + "_overrides", label + "_illegal"])
            for mode in modes:
                cells = check(b, p, row["output"], row[mode], mode)
                solved = (
                    is_solved(item, cells)
                    if test
                    else judge(item, "落子：" + " ".join(row[mode]["move"]))[2]
                )
                assert solved == row[mode]["solved"]
                if solved:
                    totals[mode].update(metrics)
                totals[mode][label + "_masked"] += bool(row["changes"])
                totals[mode][label + "_overrides"] += bool(row[mode]["override"])
    return {mode: {k: [c[k], n] for k, n in sizes.items()} for mode, c in totals.items()}


def replay(game: dict, prompts: dict, check: Callable = audit) -> Counter:
    """用實際著手重播整盤，同一開局兩種模式遇到相同局面時應有相同提案。"""
    moves = iter(game["llm"])
    counts = Counter()

    def player(b: Board, p: int, need: int, last: list, rng) -> list:
        turn = next(moves)
        prompt = make_v42.build_prompt(b, p, need, last)
        key = sha256(prompt.encode()).hexdigest()
        assert key == turn["prompt_sha256"]
        assert prompts.setdefault(key, turn["output"]) == turn["output"]
        cells = check(b, p, turn["output"], turn, game["mode"])
        assert need == 2
        kind = situation(b, p)
        assert turn["kind"] == kind
        good = None
        if kind == "block":
            good = block_solved(b, p, cells)
            if min_block(b, b.threats(other(p))) <= 2:
                counts["blockable"] += 1
                counts["blocked"] += good
        elif kind == "win":
            good = win_solved(b, p, cells)
            counts["chances"] += 1
            counts["converted"] += good
        else:
            counts["quiet"] += 1
            after = b.copy()
            for x in cells:
                after.put(x, p)
            counts["created"] += bool(after.threats(p))
        assert good == turn["good"]
        counts["turns"] += 1
        counts["masked"] += bool(turn["changes"])
        if turn["override"]:
            counts[turn["override"] + "_overrides"] += 1
        return cells

    actual = one_game(player, [], game["opp"], game["game"], seed=0)
    assert next(moves, None) is None
    assert all(actual[k] == game[k] for k in ("moves", "color", "turns", "result"))
    return counts


def games(
    stats: dict,
    root: Path = OUT,
    modes: tuple = MODES,
    check: Callable = audit,
    adapter: Path = ADAPTER,
) -> None:
    base = read(RESULTS / f"games_{make_v42.MODEL}.jsonl")
    rows = records(
        "games", root=root, modes=modes, games=40, seed=0, opp=list(OPPONENTS), adapter=adapter
    )
    assert len(base) == 120 and len(rows) == 120 * len(modes)
    counters = {mode: Counter() for mode in modes}
    for i, original in enumerate(base):
        prompts = {}
        start = len(modes) * i
        for mode, game in zip(modes, rows[start : start + len(modes)], strict=True):
            opp = game["opp"]
            assert game["mode"] == mode and game["game"] == original["game"] == i // 3
            assert opp == original["opp"] == OPPONENTS[i % 3]
            assert game["moves"][:2] == original["moves"][:2]
            c = counters[mode]
            turn = replay(game, prompts, check)
            interventions = sum(bool(t["override"]) for t in game["llm"])
            c[opp + "_wins"] += game["result"] == "win"
            c[opp + "_draws"] += game["result"] == "draw"
            c[opp + "_wins_with_override"] += game["result"] == "win" and bool(interventions)
            c["all_moves"] += turn["turns"]
            c["all_overrides"] += interventions
            if opp != "random":
                c.update(turn)
    for mode, c in counters.items():
        for opp in OPPONENTS:
            for suffix in ("_wins", "_draws", "_wins_with_override"):
                stats[mode][opp + suffix] = [c[opp + suffix], 40]
        stats[mode].update(
            before_repair_illegal=[0, c["turns"]],
            before_repair_blockable=[c["blocked"], c["blockable"]],
            before_repair_win=[c["converted"], c["chances"]],
            threat_from_quiet_legal=[c["created"], c["quiet"]],
            nonrandom_masked=[c["masked"], c["turns"]],
            nonrandom_win_overrides=[c["win_overrides"], c["turns"]],
            nonrandom_block_overrides=[c["block_overrides"], c["turns"]],
            all_overrides=[c["all_overrides"], c["all_moves"]],
        )


def main() -> None:
    base = make_v42.MODEL
    old = score(base, make_v42.FORMAT) | pressure(base)
    assert old == json.loads((RESULTS / "comparison_v42_2000.json").read_text())[base]
    stats = questions()
    games(stats)
    for opp in OPPONENTS:
        old[opp + "_wins"] = old[opp + "_strict"]
    scores = {
        "V4.2": {k: old[k] for k in stats["A"] if k in old},
        "V4.3A": stats["A"],
        "V4.3B": stats["B"],
    }
    print(*scores)
    for key in stats["A"]:
        print(key, *(s.get(key, "—") for s in scores.values()))
    (OUT / "comparison.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
