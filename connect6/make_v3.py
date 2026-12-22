"""產生 V3 的 2,000 筆訓練資料。執行方式：python -m connect6.make_v3。"""

import json
import random
import shutil
from collections import Counter
from pathlib import Path

from .bots import bot_move
from .check_data import cells_in
from .make_data import explain, scan, tactic_example, write
from .paths import DATA_DIR, DEV_SET, TEST_SETS
from .play import opening_move
from .prompts import build_prompt, parse_prompt
from .puzzles import load_puzzles
from .rules import N, Board, name
from .search import analyze, line_of

DATA = Path(DATA_DIR)
VALID = DATA / "sft_list_v2scan_2000/valid.jsonl"
OUT = DATA / "sft_list_v3scan_2000"
# 對局只取每盤一個局面。另保留五種戰術題，避免只學會防守。
GAMES = {"diagonal": 500, "straight": 250, "opening": 300, "blocked": 100, "finish": 100}
TACTICS = {"block": 150, "win": 100, "race": 100, "block2": 200, "force": 200}


def key(board: Board, player: int) -> tuple:
    """將旋轉與鏡射後相同的棋盤視為同一題。"""
    stones = [(r, c, v) for r, row in enumerate(board.g) for c, v in enumerate(row) if v]
    versions = []
    for _ in range(4):
        versions.append(tuple(sorted(stones)))
        versions.append(tuple(sorted((r, N - 1 - c, v) for r, c, v in stones)))
        stones = [(c, N - 1 - r, v) for r, c, v in stones]
    return player, min(versions)


def reserved() -> set:
    """排除驗證、開發、測試與舊版評測對局。舊對局只用於排除重複。"""
    seen = {key(p["board"], p["player"]) for path in TEST_SETS for p in load_puzzles(path)}
    for path in (VALID, Path(DEV_SET)):
        for line in path.read_text().splitlines():
            b, p, _ = parse_prompt(json.loads(line)["prompt"])
            seen.add(key(b, p))
    for path in Path("results/connect6").glob("games_list_v2scan_*.jsonl"):
        for line in path.read_text().splitlines():
            b = Board()
            for move in json.loads(line)["moves"]:
                p = b.to_move()
                seen.add(key(b, p))
                for cell in cells_in(" ".join(move)):
                    b.put(cell, p)
    return seen


def play_turn(b: Board, move: list) -> None:
    p = b.to_move()
    for x in move:
        b.put(x, p)


def sample_game(group: str, rng: random.Random) -> dict | None:
    """比照評測先隨機開局，再讓啟發式程式與不同強度的對手下到第一次出現威脅。"""
    b = Board()
    stop = rng.randint(2, 6) if group == "opening" else 8
    attacker = rng.choice([1, 2])
    for turn in range(stop):
        p = b.to_move()
        if turn < 2 or (p != attacker and rng.random() < 0.5):
            last = opening_move(b, b.stones_this_turn(), rng)
        else:
            last = bot_move(b, p, 2, rng)
        play_turn(b, last)
        threats = b.threats(p)
        if threats:
            break

    if group == "opening":
        if threats:
            return None
        want = "quiet"
    else:
        if not threats:
            return None
        if group in ("diagonal", "straight"):
            directions = {line_of(w)[0] for w in threats}
            if len(directions) != 1 or all(next(iter(directions))) != (group == "diagonal"):
                return None
            want = "block"
        elif group == "blocked":
            # 已經被擋住的四子連線：教模型辨認被占用的點，避免誤判成可取勝。
            kind, last = analyze(b, b.to_move(), 2, rng)
            if kind != "block":
                return None
            play_turn(b, last)
            want = "quiet"
        else:
            # 對手漏擋，換原本製造威脅的一方取勝。
            last = opening_move(b, 2, rng)
            play_turn(b, last)
            want = "win"

    p = b.to_move()
    kind, move = analyze(b, p, 2, rng)
    if kind != want:
        return None
    return dict(board=b, player=p, last=last, kind=kind, move=move, type="play")


def example(ex: dict, group: str) -> dict:
    b, p, kind, move = ex["board"], ex["player"], ex["kind"], ex["move"]
    reason = explain(b, p, kind, move)
    answer = " ".join(map(name, move))
    return {
        "prompt": build_prompt("list", b, p, 2, ex["last"], think=False),
        "completion": f"{scan(b, p)}理由：{reason}\n落子：{answer}<|im_end|>",
        "type": ex["type"],
        "kind": kind,
        "group": group,
    }


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"已存在，停止以免覆寫：{OUT}")
    seen = reserved()
    rng = random.Random(3107)
    rows = []
    for group, target in (GAMES | TACTICS).items():
        count = 0
        for _ in range(100 * target):
            ex = sample_game(group, rng) if group in GAMES else tactic_example(group, rng)
            if ex is None:
                continue
            pos = key(ex["board"], ex["player"])
            if pos in seen:
                continue
            seen.add(pos)
            rows.append(example(ex, group))
            count += 1
            if count == target:
                break
        if count != target:
            raise RuntimeError(f"{group} 只產生了 {count} 筆")
        print(group, count, flush=True)
    rng.shuffle(rows)
    print(Counter(row["kind"] for row in rows))
    OUT.mkdir()
    write(OUT / "train.jsonl", rows)
    shutil.copyfile(VALID, OUT / "valid.jsonl")


if __name__ == "__main__":
    main()
