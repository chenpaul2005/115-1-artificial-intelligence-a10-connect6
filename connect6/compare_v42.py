"""重播 V4、V4.1、V4.2 相同的 120 個開局，另記錄代下前的進攻與防守。"""

import json

from . import directional, make_v42, occupancy
from .check_data import cells_in
from .compare_v31 import games, predictions, questions
from .compare_v4 import first_illegal
from .directional import RESULTS
from .paths import DEV_SET
from .rules import BLACK, WHITE, Board, other
from .search import min_block
from .v3_challenge import CHALLENGE


def pressure(model: str) -> dict:
    """只看對啟發式與搜尋程式，遇到首次違規就判負，不納入代下的著手或後續局面。"""
    rows = predictions(model, f"games_{model}")
    created = quiet = counter = blocked = dense = covered = wins = chances = 0
    for game in rows:
        if game["opp"] == "random":
            continue
        board = Board()
        player = BLACK if game["color"] == "black" else WHITE
        log = iter(game["llm"])
        for turn, move in enumerate(game["moves"]):
            p = board.to_move()
            cells = cells_in(" ".join(move))
            if turn >= 2 and p == player:
                answer = next(log)
                assert answer["played"] == move
                kind = answer["kind"]
                if kind == "win":
                    chances += 1
                    wins += answer["good"]
                if kind == "block" and len(make_v42.groups(board)) > 8:
                    if min_block(board, board.threats(other(p))) <= 2:
                        dense += 1
                        covered += answer["good"]
                if answer["illegal"]:
                    break
                for cell in cells:
                    board.put(cell, p)
                if kind == "other":
                    quiet += 1
                    created += bool(board.threats(p))
                elif kind == "block" and answer["good"]:
                    blocked += 1
                    counter += bool(board.threats(p))
            else:
                for cell in cells:
                    board.put(cell, p)
    return {
        "threat_from_quiet_legal": [created, quiet],
        "threat_from_good_block": [counter, blocked],
        "before_repair_dense_blockable": [covered, dense],
        "before_repair_win": [wins, chances],
    }


def score(model: str, fmt: str) -> dict:
    predictions(model, f"dev_{model}", data=DEV_SET, fmt=fmt)
    predictions(model, f"early_v3_{model}", data=str(CHALLENGE), fmt=fmt)
    predictions(model, f"games_{model}", fmt=fmt)
    return questions(model, fmt=fmt) | games(model) | first_illegal(model)


def main() -> None:
    previous = json.loads((RESULTS / "comparison_v41_2000.json").read_text())
    scores = {}
    for model, fmt in (
        (directional.MODEL, "directional"),
        (occupancy.MODEL, occupancy.FORMAT),
        (make_v42.MODEL, make_v42.FORMAT),
    ):
        stats = score(model, fmt)
        if model != make_v42.MODEL and stats != previous[model]:
            raise ValueError(f"{model} 重新計分不符")
        scores[model] = stats | pressure(model)
    print(*scores)
    for metric in scores[directional.MODEL]:
        print(metric, *(s[metric] for s in scores.values()))
    (RESULTS / "comparison_v42_2000.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
