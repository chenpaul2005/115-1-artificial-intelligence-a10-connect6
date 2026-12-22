"""V5：從另開的 V4.5 勝局學落點，另產生五類戰術題，排除既有評測局面。"""

import json
import random
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from . import make_v42
from .check_data import cells_in, check_row
from .directional import RESULTS
from .eval_v43 import TOKENS, decoder, make_player
from .eval_v44 import key as prompt_key
from .make_data import tactic_example, write
from .make_v3 import key, play_turn
from .make_v31 import read
from .paths import DATA_DIR, MODEL_4BIT
from .play import opening_move
from .play_llm import one_game
from .prompts import parse_prompt
from .rules import BLACK, WHITE, Board, other
from .search import min_block, new_threats

MODEL = "dir_v5scan_2000"
ADAPTER = Path("models/adapters") / MODEL
DATA = Path(DATA_DIR) / f"sft_{MODEL}"
OUT = RESULTS / "v5"
PAUSE = OUT / "PAUSE"
SEED = 50121
TARGET = 1400


def exclusions() -> set:
    """先排除驗證、開發、測試與舊版對局。再排除舊訓練資料，含旋轉及鏡射。"""
    seen = make_v42.exclusions()
    for version in ("v43", "v44", "v45"):
        for game in read(RESULTS / version / "games.jsonl"):
            b = Board()
            for move in game["moves"]:
                seen.add(key(b, b.to_move()))
                play_turn(b, cells_in(" ".join(move)))
    for folder in Path(DATA_DIR).glob("sft_*"):
        if folder == DATA or not folder.is_dir():
            continue
        for path in folder.glob("*.jsonl"):
            if path.name not in ("train.jsonl", "valid.jsonl"):
                continue
            for row in read(path):
                b, p, _ = parse_prompt(row["prompt"])
                seen.add(key(b, p))
    return seen


def remember(scratch: Path, game: list, predict: Callable) -> Callable:
    """同一盤的兩種模式可以共用相同提示詞的提案。續跑時先還原該盤已完成的推論。"""
    state = json.loads(scratch.read_text()) if scratch.exists() else {}
    answers = state["answers"] if state.get("game") == game else {}

    def cached(prompt: str, board: Board, need: int) -> dict:
        k = prompt_key(prompt)
        hit = k in answers
        if not hit:
            answers[k] = predict(prompt, board, need)
            tmp = scratch.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(game=game, answers=answers), ensure_ascii=False))
            tmp.replace(scratch)
        return answers[k] | {"prompt_sha256": k, "reused": hit}

    return cached


def examples(game: dict, seen: set) -> list[dict]:
    """從勝局逐手重建局面，僅採用當時的棋盤和上一手，重新撰寫與落點相符的理由。"""
    if game["result"] != "win":
        return []
    b = Board()
    us = BLACK if game["color"] == "black" else WHITE
    last = None
    turns = iter(game["llm"])
    rows = []
    for i, names in enumerate(game["moves"]):
        move = cells_in(" ".join(names))
        if i >= 2 and b.to_move() == us:
            turn = next(turns)
            assert names == turn["move"]
            prompt = make_v42.build_prompt(b, us, 2, last)
            assert prompt_key(prompt) == turn["prompt_sha256"]
            pos = key(b, us)
            if pos not in seen and i < 32:
                kind = turn["kind"]
                made = new_threats(b, us, move)
                if kind == "other":
                    kind = "force" if min_block(b, made, move) == 3 else "quiet"
                group = kind
                if kind == "quiet":
                    group = "attack" if made else "setup"
                if kind == "block" and made:
                    group = "counter"
                if not (kind == "block" and min_block(b, b.threats(other(us))) == 3):
                    row = make_v42.game_row(b, us, last, kind, move, group)
                    if turn["override"] == "chain":
                        row["completion"] = row["completion"].replace(
                            "\n落子：", "對手即使全擋，我方下一手還能製造兩子擋不完的威脅。\n落子："
                        )
                        row["group"] = "chain"
                    assert row["prompt"] == prompt
                    assert check_row(row) == (kind, None)
                    rows.append(row | dict(game=game["game"], opp=game["opp"], turn=i))
                    seen.add(pos)
        play_turn(b, move)
        last = move
    assert next(turns, None) is None and b.has_six(us)
    return rows


def opening(opp: str, i: int) -> tuple:
    rng = random.Random(f"{SEED}-{opp}-{i}")
    b = Board()
    for _ in range(2):
        play_turn(b, opening_move(b, b.stones_this_turn(), rng))
    return key(b, b.to_move())


def tournament(seen: set) -> list[dict]:
    from mlx_lm import load

    folder = OUT / "teacher"
    folder.mkdir(exist_ok=True)
    scratch = OUT / "teacher_turns.json"
    rows = []
    predict = None
    for i in range(2000):
        if PAUSE.exists():
            raise SystemExit(75)
        opp = "heuristic" if (i // 2) % 3 == 0 else "search"
        path = folder / f"{i:04}.json"
        pos = opening(opp, i)
        if pos in seen:
            assert not path.exists()
            continue
        if path.exists():
            game = json.loads(path.read_text())
            assert (game["seed"], game["game"], game["opp"]) == (SEED, i, opp)
        else:
            if predict is None:
                model, tok = load(MODEL_4BIT, adapter_path=str(ADAPTER / "start_v42"))
                predict = decoder(model, tok, TOKENS)
            log = []
            player = make_player(remember(scratch, [opp, i], predict), "V4.5", log)
            game = one_game(player, log, opp, i, seed=SEED) | dict(seed=SEED, mode="V4.5")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(game, ensure_ascii=False))
            tmp.replace(path)
        rows.extend(examples(game, seen))
        seen.add(pos)
        print("teacher", i, opp, game["result"], len(rows), flush=True)
        if len(rows) >= TARGET:
            return rows[:TARGET]
    raise RuntimeError("勝局樣本不足")


def main() -> None:
    if DATA.exists():
        raise SystemExit("資料夾已存在，保留原檔")
    seen = exclusions()
    print("reserved", len(seen), flush=True)
    rows = tournament(seen)
    rng = random.Random(SEED)
    for kind in ("win", "race", "block", "block2", "force"):
        n = 0
        while n < 120:
            if PAUSE.exists():
                raise SystemExit(75)
            ex = tactic_example(kind, rng)
            b, p = ex["board"], ex["player"]
            pos = key(b, p)
            if pos in seen:
                continue
            row = make_v42.game_row(b, p, None, ex["kind"], ex["move"], "tactic")
            row["type"] = kind
            assert check_row(row) == (ex["kind"], None)
            rows.append(row)
            seen.add(pos)
            n += 1
    assert len(rows) == 2000
    rng.shuffle(rows)
    folder = OUT / "pending_data"
    folder.mkdir(exist_ok=True)
    write(folder / "train.jsonl", rows)
    shutil.copyfile(make_v42.DATA / "valid.jsonl", folder / "valid.jsonl")
    folder.rename(DATA)
    print("train", len(rows), Counter(r["group"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
