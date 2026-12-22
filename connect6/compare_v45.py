"""重播 V4.4 和 V4.5 的配對棋局，核對模型原提案、程式判斷與連續威脅。"""

import json
from collections import Counter
from pathlib import Path

from . import compare_v43 as scoring
from . import compare_v44 as prior
from .compare_v44 import placed
from .eval_v44 import proposal
from .eval_v45 import MODE, OUT, prior_proposals
from .initiative import choose
from .make_v31 import read
from .play_llm import OPPONENTS
from .puzzles import block_solved
from .rules import BLACK, WHITE, Board, check_legal, name, other, parse_move
from .search import block_moves, forcing_moves, min_block


def audit(board: Board, p: int, output: str, record: dict, mode: str) -> list:
    """先重算 V4.4，再用原搜尋程式獨立核對 V4.5 標示的連續必勝威脅。"""
    assert mode == MODE
    old = record | {"move": record["v44"], "override": record["v44_override"]}
    baseline = prior.audit(board, p, output, old, prior.MODE)
    raw = parse_move(output)
    cells, reason = choose(board, p, baseline, raw)
    assert check_legal(board, cells, 2) is None
    assert list(map(name, cells)) == record["move"]
    assert bool(record["override"]) == (set(raw) != set(cells))
    if not reason:
        assert cells == baseline and record["override"] == old["override"]
        return cells
    assert record["override"] == (reason if set(raw) != set(cells) else None)
    q = other(p)
    after = placed(board, p, cells)
    assert not board.threats(p) and not after.threats(q)
    assert not any(block_solved(after, q, m) for m in forcing_moves(after, q))
    cost = min_block(after, after.threats(p))
    if reason == "chain":
        assert cost == 2
        defenses = block_moves(after, q)
        assert defenses
        for defense in defenses:
            reply = placed(after, q, defense)
            assert not reply.threats(p)
            assert any(block_solved(reply, p, m) for m in forcing_moves(reply, p))
    elif reason == "develop":
        assert cost == 0
    else:
        assert cost in (1, 2)
        assert reason == ("counter" if board.threats(q) else "attack")
    return cells


def initiative(root: Path, label: str, scores: dict, games: list | None = None) -> None:
    """依實際落子統計首攻與反擊；兩版走出不同局面後，各自計算分母。"""
    if games is None:
        games = read(root / "games.jsonl")
    for opp in OPPONENTS:
        c = Counter()
        for g in games:
            if g["opp"] != opp:
                continue
            b = Board()
            us = BLACK if g["color"] == "black" else WHITE
            first = None
            for names in g["moves"]:
                p = b.to_move()
                required = min_block(b, b.threats(other(p))) if p == us else 0
                for x in parse_move("落子：" + " ".join(names)):
                    b.put(x, p)
                threat = bool(b.threats(p))
                if first is None and threat:
                    first = p
                if p == us and required == 1:
                    c["single"] += 1
                    c["counter"] += threat
            c["first"] += first == us
            if g["result"] == "win":
                c["wins"] += 1
                c["finish"] += bool(g["llm"][-1]["override"])
                c[g["color"]] += 1
        scores[opp + "_first_threat"] = [c["first"], 40]
        scores[opp + "_counter_when_one_suffices"] = [c["counter"], c["single"]]
        scores[opp + "_final_move_overridden_in_wins"] = [c["finish"], c["wins"]]
        for color in ("black", "white"):
            scores[f"{opp}_{color}_wins"] = [c[color], 20]
    turns = [t for g in games for t in g["llm"]]
    for action in ("attack", "counter", "develop", "chain", "force", "prevent", "win", "block"):
        scores["all_" + action + "_overrides"] = [
            sum(t["override"] == action for t in turns),
            len(turns),
        ]
    if all("source" in t for t in turns):
        scores["new_inference"] = [sum(t["source"] == root.name for t in turns), len(turns)]
    assert all(g["mode"] == label for g in games)


def pairing() -> dict:
    """固定題組必須使用同一份模型輸出；棋局相同提示詞的答案也必須相同。"""
    for stem in ("test_v1", "test_v2", "dev", "early"):
        for before, after in zip(
            read(prior.OUT / f"{stem}.jsonl"), read(OUT / f"{stem}.jsonl"), strict=True
        ):
            assert before["id"] == after["id"] and proposal(before) == proposal(after)
            assert before["prompt_sha256"] == after["prompt_sha256"]
            assert before[prior.MODE]["move"] == after[MODE]["v44"]
            assert after["source"] == "v43"
    saved = prior_proposals()
    results = {opp: Counter() for opp in OPPONENTS}
    for before, after in zip(
        read(prior.OUT / "games.jsonl"), read(OUT / "games.jsonl"), strict=True
    ):
        assert all(before[k] == after[k] for k in ("opp", "game", "color"))
        assert before["moves"][:2] == after["moves"][:2]
        results[after["opp"]][before["result"] + "_to_" + after["result"]] += 1
        for turn in after["llm"]:
            key = turn["prompt_sha256"]
            if key in saved:
                assert proposal(turn) == proposal(saved[key])
                assert turn["source"] == saved[key].get("source", "v43")
            else:
                assert turn["source"] == "v45"
        for left, right in zip(before["llm"], after["llm"]):
            assert left["prompt_sha256"] == right["prompt_sha256"]
            if left["move"] != right["move"]:
                break
    return results


def main() -> None:
    saved = json.loads((prior.OUT / "comparison.json").read_text())[prior.MODE]
    scores = {}
    for root, label, check in ((prior.OUT, prior.MODE, prior.audit), (OUT, MODE, audit)):
        stats = scoring.questions(root, (label,), check)
        scoring.games(stats, root, (label,), check)
        current = stats[label]
        if label == prior.MODE:
            assert all(saved[k] == v for k, v in current.items())
        initiative(root, label, current)
        scores[label] = current
    changes = pairing()
    for k in scores[MODE]:
        print(k, scores[prior.MODE][k], scores[MODE][k])
    print(changes)
    (OUT / "comparison.json").write_text(json.dumps(scores, indent=2) + "\n")
    (OUT / "paired_games.json").write_text(json.dumps(changes, indent=2) + "\n")


if __name__ == "__main__":
    main()
