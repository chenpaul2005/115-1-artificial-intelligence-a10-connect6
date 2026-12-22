"""V5：比較同一組開局的實戰表現，以及同一棋盤上模型能否自己選到好棋。"""

import json
from collections import Counter
from pathlib import Path

from . import compare_v43 as score
from . import compare_v45 as teacher
from . import eval_general, make_v42
from .eval_v44 import key, proposal
from .eval_v5 import ADAPTER, HYBRID, MODEL, MODES, OUT, positions
from .make_v3 import key as board_key
from .make_v31 import read
from .make_v5 import DATA
from .paths import GENERAL_SET
from .prompts import parse_prompt
from .puzzles import block_solved, win_solved
from .rules import Board, other, parse_move
from .search import min_block, new_threats


def audit(b: Board, p: int, output: str, record: dict, mode: str) -> list:
    if mode == MODEL:
        return score.audit(b, p, output, record, "A")
    assert mode == HYBRID
    return teacher.audit(b, p, output, record, teacher.MODE)


def fixed_positions() -> dict:
    """舊局面的分母完全相同。分別核對複製舊著手、攻防效果與搜尋是否接受新提案。"""
    rows = score.records(
        "positions", root=OUT, modes=MODES, adapter=ADAPTER, data=str(teacher.OUT / "games.jsonl")
    )
    cache = {}
    for game in read(OUT / "games.jsonl"):
        for turn in game["llm"]:
            k = turn["prompt_sha256"]
            assert cache.setdefault(k, proposal(turn)) == proposal(turn)
    train = {board_key(*parse_prompt(r["prompt"])[:2]) for r in read(DATA / "train.jsonl")}
    totals = {m: Counter() for m in ("V4.2", MODEL)}
    sizes = Counter()
    for row, (i, b, p, prompt, old) in zip(rows, positions(), strict=True):
        assert board_key(b, p) not in train
        k = key(prompt)
        assert i == row["id"] and row["prompt_sha256"] == k
        assert row["reused"] == (k in cache)
        if k in cache:
            assert proposal(row) == cache[k]
        for m in MODES:
            audit(b, p, row["output"], row[m], m)
        for m, source, played in (("V4.2", old, old), (MODEL, row, row[HYBRID])):
            raw = parse_move(source["output"])
            c = totals[m]
            c["match"] += set(played["proposal"]) == set(old["move"])
            c["accepted"] += not played["override"]
            if old["kind"] == "win":
                c["win"] += win_solved(b, p, raw)
            elif old["kind"] == "block" and min_block(b, b.threats(other(p))) <= 2:
                c["block"] += block_solved(b, p, raw)
            elif old["kind"] == "other":
                c["attack"] += bool(new_threats(b, p, raw))
        sizes.update(["match", "accepted"])
        if old["kind"] == "other":
            sizes["attack"] += 1
        elif old["kind"] == "win":
            sizes["win"] += 1
        elif min_block(b, b.threats(other(p))) <= 2:
            sizes["block"] += 1
    return {m: {k: [c[k], n] for k, n in sizes.items()} for m, c in totals.items()}


def general(path: Path) -> list:
    rows = read(path)
    for q, r in zip(read(Path(GENERAL_SET)), rows, strict=True):
        assert (
            q["id"] == r["id"]
            and eval_general.is_correct(r["output"], q["answers"]) == r["correct"]
        )
    return [sum(r["correct"] for r in rows), len(rows)]


def main() -> None:
    # V4.3A 是 V4.5 使用相同權重、只限制合法座標時的對照組。
    previous = score.questions()
    score.games(previous)
    assert previous["A"] == json.loads((score.OUT / "comparison.json").read_text())["V4.3A"]
    old = score.questions(teacher.OUT, (teacher.MODE,), teacher.audit)
    score.games(old, teacher.OUT, (teacher.MODE,), teacher.audit)
    teacher.initiative(teacher.OUT, teacher.MODE, old[teacher.MODE])
    assert (
        old[teacher.MODE] == json.loads((teacher.OUT / "comparison.json").read_text())[teacher.MODE]
    )
    current = score.questions(OUT, MODES, audit, ADAPTER)
    score.games(current, OUT, MODES, audit, ADAPTER)
    games = read(OUT / "games.jsonl")
    for mode in MODES:
        teacher.initiative(OUT, mode, current[mode], [g for g in games if g["mode"] == mode])
    scores = {
        "V4.3A": previous["A"],
        MODEL: current[MODEL],
        teacher.MODE: old[teacher.MODE],
        HYBRID: current[HYBRID],
    }
    general_old = general(Path("results/general") / f"{make_v42.MODEL}.jsonl")
    general_new = general(OUT / "general.jsonl")
    for label, metrics in scores.items():
        metrics["general"] = general_new if label in MODES else general_old
    changes = {}
    for old_game, g in zip(read(teacher.OUT / "games.jsonl"), games[1::2], strict=True):
        assert old_game["moves"][:2] == g["moves"][:2]
        assert all(old_game[k] == g[k] for k in ("opp", "game", "color"))
        changes.setdefault(g["opp"], Counter())[old_game["result"] + "_to_" + g["result"]] += 1
    common = fixed_positions()
    print(*scores)
    for k in current[HYBRID]:
        print(k, *(s.get(k, "—") for s in scores.values()))
    print(changes, common)
    for stem, result in (
        ("comparison", scores),
        ("paired_games", changes),
        ("same_positions", common),
    ):
        (OUT / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
