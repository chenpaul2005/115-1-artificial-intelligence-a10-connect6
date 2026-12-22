"""重播 V4、V4.1 和既有模型在相同開局下的對局。統計值為 [次數, 總數]。"""

import argparse
import json

from . import occupancy
from .compare_v31 import MODELS, games, predictions, questions
from .directional import MODEL, RESULTS
from .paths import DEV_SET
from .v3_challenge import CHALLENGE

LARGE = "list_v2scan_10000"


def baselines() -> dict:
    old = json.loads((RESULTS / "comparison_v31_2000.json").read_text())
    scores = {m: questions(m) | games(m) for m in MODELS}
    if scores != old:
        raise ValueError("舊版模型重新計分的結果不符")
    # 10,000 筆版本沒有開局題組的預測，不填入未評測的項目。
    scores[LARGE] = questions(LARGE, include_early=False) | games(LARGE, recorded=100)
    return scores


def first_illegal(model: str) -> dict:
    """非隨機對手每盤只看首次違規，是否有重下自己上一手的位置。"""
    rows = predictions(model, f"games_{model}")
    games_played = illegal = reused = 0
    for game in rows:
        if game["opp"] == "random" or game["game"] >= 40:
            continue
        games_played += 1
        previous = game["moves"][0 if game["color"] == "black" else 1]
        for turn in game["llm"]:
            if turn["illegal"]:
                illegal += 1
                reused += bool(set(previous).intersection(turn["move"]))
                break
            previous = turn["played"]
    return {"forfeit": [illegal, games_played], "reused_previous": [reused, illegal]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v41", action="store_true", help="加入 V4.1，結果另存新檔")
    args = ap.parse_args()
    scores = baselines()
    predictions(MODEL, f"dev_{MODEL}", data=DEV_SET, fmt="directional")
    predictions(MODEL, f"early_v3_{MODEL}", data=str(CHALLENGE), fmt="directional")
    predictions(MODEL, f"games_{MODEL}", fmt="directional")
    scores[MODEL] = questions(MODEL, fmt="directional") | games(MODEL)
    out = RESULTS / "comparison_v4_2000.json"
    if args.v41:
        if scores != json.loads(out.read_text()):
            raise ValueError("V4 原始比較與重新計分的結果不符")
        new = occupancy.MODEL
        fmt = occupancy.FORMAT
        predictions(new, f"dev_{new}", data=DEV_SET, fmt=fmt)
        predictions(new, f"early_v3_{new}", data=str(CHALLENGE), fmt=fmt)
        predictions(new, f"games_{new}", fmt=fmt)
        scores[new] = questions(new, fmt=fmt) | games(new)
        for model in scores:
            scores[model].update(first_illegal(model))
        out = RESULTS / "comparison_v41_2000.json"
    print(*scores)
    for metric in scores[MODEL]:
        print(metric, *(s.get(metric, "—") for s in scores.values()))
    out.write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
