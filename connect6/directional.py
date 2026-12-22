"""V4：在座標清單後補上同色共線的棋子，保留 V3.1 的局面與標準回答。"""

from collections import defaultdict
from pathlib import Path

from .make_data import DIR_NAME, SIDE, write
from .make_v31 import OUT as SOURCE
from .make_v31 import read
from .paths import DATA_DIR
from .prompts import build_prompt_list, parse_prompt
from .rules import BLACK, DIRS, N, WHITE, Board, name

MODEL = "dir_v4scan_2000"
DATA = Path(DATA_DIR) / f"sft_{MODEL}"
ADAPTER = Path("models/adapters") / MODEL
RESULTS = Path("results/connect6")
MARK = "其餘都是空點。"


def line_index(board: Board) -> str:
    """按方向分組，整條線上同色至少三子就列出，不考慮間距或阻擋。"""
    groups = defaultdict(list)
    for r in range(N):
        for c in range(N):
            side = board.get((r, c))
            if side in (BLACK, WHITE):
                for i, (dr, dc) in enumerate(DIRS):
                    groups[side, i, dr * c - dc * r].append((r, c))
    # 不挑選較有利的線。局面太密時只給完整座標清單，避免訓練記憶體不足。
    lines = []
    for (side, i, _), cells in sorted(groups.items()):
        if len(cells) >= 3:
            stones = "、".join(name(x) for x in cells)
            lines.append(f"{SIDE[side]}{DIR_NAME[DIRS[i]]}（{stones}）")
    if not lines or len(lines) > 8:
        return ""
    return "\n同色三子以上共線（含間隔或被擋住的線）：\n" + "\n".join(lines)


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
