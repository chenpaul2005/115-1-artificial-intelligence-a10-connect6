"""產生 V3.1 的 2,000 筆訓練資料。執行方式：python -m connect6.make_v31。"""

import json
import random
import shutil
from collections import Counter
from pathlib import Path

from .check_data import cells_in
from .make_data import write
from .make_v3 import DATA, VALID, key, play_turn, reserved
from .prompts import parse_prompt
from .rules import BLACK, COLS, WHITE, Board, check_legal, name, parse_move
from .v3_challenge import CHALLENGE

OUT = DATA / "sft_list_v31scan_2000"
V2 = VALID.with_name("train.jsonl")
V3 = DATA / "sft_list_v3scan_2000/train.jsonl"
# 保留 V2 原本的五種戰術題與對局比例。開局防守沿用 V3 約 2:1 的方向比例。
BASE = {"win": 225, "block": 225, "block2": 225, "race": 225, "force": 225, "play": 375}
DEFENSE = {"diagonal": 267, "straight": 133}
VERIFY = {"blocked": 40, "opening": 30, "finish": 30}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def held_out() -> set:
    """除 V3 已保留的局面外，排除新增的開局評測與 V3 評測對局（含旋轉、鏡射）。"""
    seen = reserved()
    for row in read(CHALLENGE):
        board, p, _ = parse_prompt(row["prompt"])
        seen.add(key(board, p))
    for game in read(Path("results/connect6/games_list_v3scan_2000.jsonl")):
        board = Board()
        for move in game["moves"]:
            seen.add(key(board, board.to_move()))
            play_turn(board, cells_in(" ".join(move)))
    return seen


def verify_text(board: Board, move: list) -> str:
    """逐欄列出黑白棋占用的列號，明確比對兩個落點。"""
    if check_legal(board, move, 2):
        raise ValueError("核對範例必須是合法的兩子著手")
    parts = []
    for col in sorted({c for _, c in move}):

        def occupied(side: int) -> str:
            return (
                "、".join(str(i + 1) for i, row in enumerate(board.g) if row[col] == side) or "無"
            )

        parts.append(f"{COLS[col]} 欄（黑棋列號：{occupied(BLACK)}，白棋列號：{occupied(WHITE)}）")
    a, b = map(name, move)
    return "核對" + "、".join(parts) + f"，{a} 和 {b} 是兩個不同的空點。"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"已存在，停止以免覆寫：{OUT}")
    seen = held_out()
    rng = random.Random(31001)
    rows = []
    for path, mix, quota in ((V2, "base", BASE), (V3, "defense", DEFENSE), (V3, "verify", VERIFY)):
        remaining = Counter(quota)
        pool = read(path)
        rng.shuffle(pool)
        for row in pool:
            group = row.get("group", row["type"])
            if not remaining[group]:
                continue
            board, p, _ = parse_prompt(row["prompt"])
            pos = key(board, p)
            if pos in seen:
                continue
            if mix == "verify":
                move = parse_move(row["completion"])
                # 至少一個落點與既有棋子同欄，避免只核對兩個全空欄。
                if not any(line[c] for _, c in move for line in board.g):
                    continue
                check = verify_text(board, move)
                row["completion"] = row["completion"].replace("理由：", "理由：" + check, 1)
            rows.append(row | {"mix": mix})
            seen.add(pos)
            remaining[group] -= 1
        if remaining.total():
            raise RuntimeError(f"{mix} 筆數不足：{+remaining}")
    rng.shuffle(rows)
    OUT.mkdir()
    write(OUT / "train.jsonl", rows)
    shutil.copyfile(VALID, OUT / "valid.jsonl")
    print(len(rows), Counter(row["mix"] for row in rows), Counter(row["kind"] for row in rows))


if __name__ == "__main__":
    main()
