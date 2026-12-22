"""V4.2：保留 V4 戰術題，另由新對局產生進攻、防守與密集局面。"""

import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from . import directional
from .bots import bot_move, near_cells
from .check_data import cells_in
from .make_data import DIR_NAME, SIDE, direction, explain, scan, write
from .make_v3 import key, play_turn
from .make_v31 import held_out, read
from .paths import DATA_DIR
from .play import opening_move
from .prompts import build_prompt_list, parse_prompt
from .rules import DIRS, Board, name
from .search import analyze, new_threats

MODEL = "dir_v42scan_2000"
DATA = Path(DATA_DIR) / f"sft_{MODEL}"
ADAPTER = Path("models/adapters") / MODEL
FORMAT = "compact"
QUOTA = {
    "setup": 100,
    "attack": 250,
    "finish": 50,
    "defend": 220,
    "counter": 80,
    "crowded": 200,
}


def groups(board: Board) -> list:
    """沿用 V4 的同色三子共線條件，超過八組時依同色子數排序。"""
    lines = defaultdict(list)
    for r, row in enumerate(board.g):
        for c, side in enumerate(row):
            if side:
                for i, (dr, dc) in enumerate(DIRS):
                    lines[side, i, dr * c - dc * r].append((r, c))
    selected = [(k, lines[k]) for k in sorted(lines) if len(lines[k]) >= 3]
    if len(selected) > 8:
        selected.sort(key=lambda item: -len(item[1]))
    return selected


def extend(prompt: str, board: Board) -> str:
    """不評估棋力。對局若有上一手，附上棋子周圍一格內的空點。"""
    if prompt.count(directional.MARK) != 1:
        raise ValueError("需要原始的座標清單提示詞")
    lines = []
    for (side, i, _), cells in groups(board)[:10]:
        stones = "、".join(map(name, cells))
        lines.append(f"{SIDE[side]}{DIR_NAME[DIRS[i]]}（{stones}）")
    extra = ""
    if lines:
        extra = "\n同色三子以上共線（含間隔或被擋住的線）：\n" + "\n".join(lines)
    if "對手上一手：（無）" not in prompt:
        # 依座標排序，避免提示空點優先順序。空點太多時先列中央附近。
        cells = sorted(near_cells(board, dist=1))
        cells.sort(key=lambda x: (x[0] - 9) ** 2 + (x[1] - 9) ** 2)
        empty = "、".join(map(name, sorted(cells[:48], key=lambda x: (x[1], x[0]))))
        extra += f"\n棋子周圍的空點（最多列出 48 點，其他空點也可下）：{empty}"
    return prompt.replace(directional.MARK, directional.MARK + extra)


def build_prompt(board: Board, p: int, need: int, last: list | None) -> str:
    return extend(build_prompt_list(board, p, need, last), board)


def exclusions() -> set:
    """除了測試題組，也排除歷代對局及其旋轉、鏡射。"""
    seen = held_out()
    for pattern in ("games_list_v31*.jsonl", "games_dir_*.jsonl", "previous_v4_strict.jsonl"):
        for path in directional.RESULTS.glob(pattern):
            for game in read(path):
                board = Board()
                for move in game["moves"]:
                    seen.add(key(board, board.to_move()))
                    play_turn(board, cells_in(" ".join(move)))
    return seen


def fresh_game(rng: random.Random) -> Iterator[tuple]:
    """與評測相同的兩手隨機開局。讓搜尋程式輪流執黑白，另混入雙方都用搜尋的對局。"""
    board = Board()
    last = []
    student = rng.choice((1, 2, None))
    for turn in range(17):
        p = board.to_move()
        if turn < 2:
            move = opening_move(board, board.stones_this_turn(), rng)
        elif student is None or p == student:
            kind, move = analyze(board, p, 2, rng)
            if kind == "lost":
                return
            yield board, p, last, kind, move
        else:
            move = bot_move(board, p, 2, rng)
        play_turn(board, move)
        if board.has_six(p):
            return
        last = move


def game_row(b: Board, p: int, last: list, kind: str, move: list, group: str) -> dict:
    a, c = map(name, move)
    reason = explain(b, p, kind, move)
    made = [] if kind in ("win", "force") else new_threats(b, p, move)
    if group == "attack":
        line = direction(made[0])
        reason = f"下 {a}、{c} 可以在{line}上形成威脅，若對手不擋，我方下一手就能連成六子。"
    if kind == "block" and made:
        reason += f"同時在{direction(made[0])}上形成我方的威脅。"
    if group == "crowded":
        reason = f"確認 {a}、{c} 是兩個不同的空點。" + reason
    return {
        "prompt": build_prompt(b, p, 2, last),
        "completion": f"{scan(b, p)}理由：{reason}\n落子：{a} {c}<|im_end|>",
        "type": "play",
        "kind": kind,
        "group": group,
    }


def main() -> None:
    if DATA.exists():
        raise SystemExit(f"已存在，停止以免覆寫：{DATA}")
    rng = random.Random(42019)
    seen = exclusions()
    rows = []
    counts = Counter()
    pool = read(directional.SOURCE / "train.jsonl")
    rng.shuffle(pool)
    for row in pool:
        b, p, _ = parse_prompt(row["prompt"])
        pos = key(b, p)
        if row["type"] != "play" and counts[row["type"]] < 220 and pos not in seen:
            rows.append(row | {"prompt": extend(row["prompt"], b), "group": "replay"})
            counts[row["type"]] += 1
        seen.add(pos)
    if len(rows) != 1100:
        raise ValueError(f"戰術題不足：{counts}")
    print("V4", counts, flush=True)
    remaining = Counter(QUOTA)
    for game in range(1, 3001):
        if (ADAPTER / "PAUSE").exists():
            raise SystemExit(75)
        for b, p, last, kind, move in fresh_game(rng):
            if kind in ("force", "win"):
                group = "finish"
            elif kind == "block":
                group = "counter" if new_threats(b, p, move) else "defend"
            else:
                group = "attack" if new_threats(b, p, move) else "setup"
                if group == "setup" and b.count(p) > 5:
                    continue
            if remaining["crowded"] and len(groups(b)) > 8 and group != "counter":
                group = "crowded"
            if not remaining[group]:
                continue
            pos = key(b, p)
            if pos in seen:
                continue
            rows.append(game_row(b, p, last, kind, move, group))
            seen.add(pos)
            remaining[group] -= 1
        if game % 50 == 0 or not remaining.total():
            print(game, "局，尚缺", +remaining, flush=True)
        if not remaining.total():
            break
    if remaining.total():
        raise ValueError(f"對局題不足：{+remaining}")
    rng.shuffle(rows)
    valid = read(directional.SOURCE / "valid.jsonl")
    for row in valid:
        board, _, _ = parse_prompt(row["prompt"])
        row["prompt"] = extend(row["prompt"], board)
    DATA.mkdir()
    write(DATA / "train.jsonl", rows)
    write(DATA / "valid.jsonl", valid)
    print(len(rows), Counter(r["group"] for r in rows), Counter(r["kind"] for r in rows))


if __name__ == "__main__":
    main()
