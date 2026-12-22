"""核對 V4.3A、V4.3B 與 V4.4 的提案來源、程式改下、解題結果和完整棋局。"""

import json
from collections import Counter

from . import compare_v43 as old
from .eval_v44 import MODE, OUT, load_proposals, proposal
from .lookahead import plan
from .make_v31 import read
from .puzzles import block_solved, win_solved
from .rules import Board, check_legal, name, other, parse_move
from .search import forcing_moves, min_block


def placed(board: Board, p: int, cells: list) -> Board:
    after = board.copy()
    for x in cells:
        after.put(x, p)
    return after


def audit(board: Board, p: int, output: str, record: dict, mode: str) -> list:
    """從棋盤重算勝負。預防性改下須能指出舊選擇允許的具體必勝回應。"""
    assert mode == MODE
    preliminary = record | {"move": record["immediate"], "override": record["immediate_override"]}
    baseline = old.audit(board, p, output, preliminary, "B")
    raw = parse_move(output)
    cells, action, risk = plan(board, p, raw)
    assert list(map(name, cells)) == record["move"] and check_legal(board, cells, 2) is None
    assert list(map(name, risk)) == record["risk"] and action == record["override"]
    assert bool(action) == (set(cells) != set(raw))
    q = other(p)
    if risk:
        before = placed(board, p, baseline)
        assert not before.threats(q) and check_legal(before, risk, 2) is None
        reply = placed(before, q, risk)
        assert not reply.threats(p) and min_block(reply, reply.threats(q)) == 3
    if action in ("force", "prevent"):
        assert not win_solved(board, p, baseline)
        assert block_solved(board, p, cells)
        after = placed(board, p, cells)
        if action == "force":
            assert min_block(after, after.threats(p)) == 3
        else:
            assert risk
            # 以既有搜尋程式再檢查：對手若還要防守，反擊時必須同時全擋。
            assert not any(block_solved(after, q, m) for m in forcing_moves(after, q))
    else:
        assert cells == baseline and action == record["immediate_override"]
    return cells


def interventions(stats: dict) -> None:
    """題組只允許重用同題提案。對局只允許重用提示詞完全相同的提案。"""
    for stem in ("test_v1", "test_v2", "dev", "early"):
        for prior, row in zip(
            read(old.OUT / f"{stem}.jsonl"), read(OUT / f"{stem}.jsonl"), strict=True
        ):
            assert prior["id"] == row["id"] and proposal(prior) == proposal(row)
            assert prior["B"]["move"] == row[MODE]["immediate"]
    prior = load_proposals()
    games = read(OUT / "games.jsonl")
    for game in games:
        for turn in game["llm"]:
            k = turn["prompt_sha256"]
            if k in prior:
                assert turn["source"] == "v43" and proposal(turn) == prior[k]
            else:
                assert turn["source"] == "v44"
    strong = [g for g in games if g["opp"] != "random"]
    turns = [t for g in strong for t in g["llm"]]
    counts = Counter(t["override"] for t in turns)
    for action in ("force", "prevent"):
        stats[f"nonrandom_{action}_overrides"] = [counts[action], len(turns)]
    stats["nonrandom_risk"] = [sum(bool(t["risk"]) for t in turns), len(turns)]
    all_turns = [t for g in games for t in g["llm"]]
    stats["new_inference"] = [sum(t["source"] == "v44" for t in all_turns), len(all_turns)]


def main() -> None:
    previous = json.loads((old.OUT / "comparison.json").read_text())
    base = old.questions()
    old.games(base)
    scores = {}
    for m in old.MODES:
        label = f"V4.3{m}"
        assert previous[label] == base[m]
        scores[label] = base[m]
    current = old.questions(OUT, (MODE,), audit)
    old.games(current, OUT, (MODE,), audit)
    scores[MODE] = current[MODE]
    interventions(scores[MODE])
    print(*scores)
    for key in scores[MODE]:
        print(key, *(s.get(key, "—") for s in scores.values()))
    (OUT / "comparison.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
