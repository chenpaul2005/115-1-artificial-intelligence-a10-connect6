"""V4.1：對 V4 選到的每一條線，同時列出黑棋、白棋與空點。"""

from collections import defaultdict
from pathlib import Path

from .directional import MARK, SOURCE
from .make_data import DIR_NAME, write
from .make_v31 import read
from .paths import DATA_DIR
from .prompts import build_prompt_list, parse_prompt
from .rules import BLACK, DIRS, EMPTY, N, SYM, WHITE, Board, name

MODEL = "dir_v41scan_2000"
DATA = Path(DATA_DIR) / f"sft_{MODEL}"
ADAPTER = Path("models/adapters") / MODEL
FORMAT = "occupancy"


def full_line(cell: tuple[int, int], direction: tuple[int, int]) -> list[tuple[int, int]]:
    """從棋盤邊界開始，沿指定方向走完同一條線。"""
    r, c = cell
    dr, dc = direction
    while 0 <= r - dr < N and 0 <= c - dc < N:
        r, c = r - dr, c - dc
    cells = []
    while 0 <= r < N and 0 <= c < N:
        cells.append((r, c))
        r, c = r + dr, c + dc
    return cells


def line_index(board: Board) -> str:
    """沿用 V4 的篩選條件與八組上限，兩色都入選的同一條線只列一次。"""
    groups = defaultdict(list)
    for r in range(N):
        for c in range(N):
            side = board.get((r, c))
            if side != EMPTY:
                for i, (dr, dc) in enumerate(DIRS):
                    groups[side, i, dr * c - dc * r].append((r, c))
    selected = [k for k in sorted(groups) if len(groups[k]) >= 3]
    if not selected or len(selected) > 8:
        return ""
    lines = {}
    for side, i, offset in selected:
        if (i, offset) in lines:
            continue
        cells = full_line(groups[side, i, offset][0], DIRS[i])
        pattern = "".join(SYM[board.get(x)] for x in cells)
        parts = [DIR_NAME[DIRS[i]], pattern]
        for v, label in ((BLACK, "黑"), (WHITE, "白"), (EMPTY, "空")):
            coords = " ".join(name(x) for x in cells if board.get(x) == v)
            parts.append(label + " " + (coords or "無"))
        lines[i, offset] = " ".join(parts)
    return "\n共線位置（X 黑、O 白、. 空，僅空點可下）：\n" + "\n".join(lines.values())


def extend(prompt: str, board: Board) -> str:
    if prompt.count(MARK) != 1:
        raise ValueError("需要原始的座標清單提示詞")
    return prompt.replace(MARK, MARK + line_index(board))


def build_prompt(board: Board, p: int, need: int, last: list | None) -> str:
    return extend(build_prompt_list(board, p, need, last), board)


def main() -> None:
    DATA.mkdir()
    for split in ("train", "valid"):
        rows = read(SOURCE / f"{split}.jsonl")
        changed = 0
        for row in rows:
            original = row["prompt"]
            board, _, _ = parse_prompt(original)
            row["prompt"] = extend(original, board)
            changed += original != row["prompt"]
        write(DATA / f"{split}.jsonl", rows)
        print(f"{split}：{len(rows)} 筆，其中 {changed} 筆附共線資料")


if __name__ == "__main__":
    main()
