"""棋盤改用「座標清單」表示，避免模型在文字棋盤上數欄位。"""

import sys

sys.path.insert(0, "../baseline")
import connect6 as c  # noqa: E402
from run_test import COLOR, RULES  # noqa: E402


def stones(board, p):
    cells = [(r, col) for r in range(c.N) for col in range(c.N) if board.g[r][col] == p]
    return "、".join(c.name(x) for x in sorted(cells, key=lambda x: (x[1], x[0]))) or "（無）"


def build_prompt_list(board, p, need, last, think=False):
    last_txt = "、".join(c.name(x) for x in last) if last else "（無）"
    user = (
        f"棋盤上的棋子（欄 A–S、列 1–19）：\n黑棋（X）：{stones(board, c.BLACK)}\n白棋（O）：{stones(board, c.WHITE)}\n"
        f"其餘都是空點。\n\n你執{COLOR[p]}。對手上一手：{last_txt}。這一手你要下 {need} 子。\n"
        f"請在最後一行用這個格式回答：落子：{'K10 L11' if need == 2 else 'J10'}"
    )
    prompt = f"<|im_start|>system\n{RULES}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
    return prompt + "<|im_start|>assistant\n<think>\n" + ("" if think else "\n</think>\n\n")
