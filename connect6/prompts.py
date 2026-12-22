"""給模型的提示詞：規則說明＋棋盤＋作答格式。

棋盤有兩種呈現方式（fmt）：
- grid：文字棋盤，19×19 的字元格。
- list：座標清單，分別列出黑棋與白棋的座標。試驗中這種方式明顯較好。

提示詞直接組成 Qwen 的聊天格式字串。不開思考模式時，在回答開頭放一個空的
<think> 區塊，模型就會直接作答。

注意：這裡的文字與試驗（connect6_pilot）完全相同。已訓練好的 adapter 是用這些
文字訓練的，修改任何一個字都會讓舊的 adapter 與舊的結果無法直接比較。
"""

import re

from .rules import BLACK, COLS, FROM_SYM, WHITE, Board, N, name

FORMATS = ("grid", "list")

COLOR = {BLACK: "黑棋（X）", WHITE: "白棋（O）"}
RULES = (
    "你正在下六子棋（Connect6）。規則：19×19 棋盤，黑棋先下。黑棋第一手只下 1 子，"
    "之後雙方每回合各下 2 子。先在橫、直或斜線上連成 6 子（或更多）者獲勝。"
    "只能下在空點（.）。座標格式為欄字母＋列數字，例如 J10。"
)
LOW = (
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly "
    "to the conclusion without unnecessary elaboration.\n\n"
)


def _answer_format(need):
    return f"請在最後一行用這個格式回答：落子：{'K10 L11' if need == 2 else 'J10'}"


def _last_text(last):
    return "、".join(name(x) for x in last) if last else "（無）"


def _assistant_start(think):
    return "<|im_start|>assistant\n<think>\n" + ("" if think else "\n</think>\n\n")


def build_prompt_grid(board, p, need, last, think=False):
    """文字棋盤版。last 是對手上一手的點（沒有就給 None）。"""
    user = (
        f"{board.render()}\n\n你執{COLOR[p]}。對手上一手：{_last_text(last)}。"
        f"這一手你要下 {need} 子。\n"
        f"{_answer_format(need)}"
    )
    system = (LOW if think else "") + RULES
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
    return prompt + _assistant_start(think)


def stones(board, p):
    """列出 p 的所有棋子座標（先依欄、再依列排序）。"""
    cells = [(r, col) for r in range(N) for col in range(N) if board.g[r][col] == p]
    return "、".join(name(x) for x in sorted(cells, key=lambda x: (x[1], x[0]))) or "（無）"


def build_prompt_list(board, p, need, last, think=False):
    """座標清單版：不畫棋盤，避免模型在文字棋盤上數錯欄位。"""
    user = (
        f"棋盤上的棋子（欄 A–S、列 1–19）：\n"
        f"黑棋（X）：{stones(board, BLACK)}\n白棋（O）：{stones(board, WHITE)}\n"
        f"其餘都是空點。\n\n你執{COLOR[p]}。對手上一手：{_last_text(last)}。"
        f"這一手你要下 {need} 子。\n"
        f"{_answer_format(need)}"
    )
    prompt = f"<|im_start|>system\n{RULES}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
    return prompt + _assistant_start(think)


def build_prompt(fmt, board, p, need, last, think=False):
    """依 fmt 選擇棋盤呈現方式。"""
    if fmt == "list":
        return build_prompt_list(board, p, need, last, think)
    return build_prompt_grid(board, p, need, last, think)


def parse_prompt(prompt):
    """從提示詞還原（棋盤, 輪到誰, 要下幾子）；兩種呈現方式都能讀。

    檢查資料檔時使用：直接讀寫出去的文字，確認它和原本的局面一致。
    """
    user = prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
    lines = user.splitlines()
    board = Board()
    if user.startswith("棋盤上的棋子"):  # 座標清單
        for p, tag in ((BLACK, "黑棋（X）："), (WHITE, "白棋（O）：")):
            text = next(ln for ln in lines if ln.startswith(tag))[len(tag) :]
            for nm in text.split("、"):
                if nm != "（無）":
                    board.put((int(nm[1:]) - 1, COLS.index(nm[0])), p)
    else:  # 文字棋盤：第 1 行是欄名，接著 19 行由第 19 列到第 1 列
        for ln in lines[1 : N + 1]:
            r = int(ln[:2]) - 1
            for c, ch in enumerate(ln[4:].split(" ")):
                board.put((r, c), FROM_SYM[ch])
    p = BLACK if "你執黑棋" in user else WHITE
    need = int(re.search(r"這一手你要下 (\d) 子", user).group(1))
    return board, p, need
