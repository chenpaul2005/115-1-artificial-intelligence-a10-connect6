"""檢查資料檔的內容是否正確（只讀寫出去的文字，不依賴產生資料時的程式狀態）。

對 train.jsonl、valid.jsonl 的每一筆：從提示詞還原棋盤，從標準回答取出著手，確認

1. 輪到的人、要下的子數，和棋盤上的棋子數相符。
2. 著手合法（數量正確、在棋盤內、下在空點）。
3. 著手符合當時的局面：自己有威脅時要連成六子；對手有威脅時要全部擋住；
   標為 force 的要讓對手 2 子擋不完；標為 quiet 的局面確實沒有威脅、也沒有必勝手。
4. 理由裡提到的棋子確實在棋盤上、屬於理由所說的那一方，而且「已有幾子」和
   列出的棋子數相同。

5. 回答如果在理由之前先列出雙方的威脅（--answer scan 的資料）：顏色要對、
   列出的每一條都是真的威脅、條數和棋盤上的威脅相同，沒有威脅時寫「無」。

任何一筆不符合就以錯誤結束。

執行（在 Project/ 內）：
    python -m connect6.check_data --data data/connect6/sft_list_v2_400
"""

import argparse
import collections
import json
import re
import sys

from .prompts import parse_prompt
from .puzzles import block_solved, win_solved
from .rules import BLACK, COLS, WHITE, check_legal, other, parse_move
from .search import forcing_moves, is_forcing, line_of

NUMBER = {"一": 1, "兩": 2, "三": 3, "四": 4, "五": 5}
SIDE = {BLACK: "黑棋", WHITE: "白棋"}
SCAN = re.compile(r"(我方|對手)（(黑棋|白棋)）的威脅：(.*)")


def cells_in(text):
    """文字裡的所有座標。"""
    found = re.findall(r"([A-S])(1[0-9]|[1-9])(?![0-9])", text)
    return [(int(n) - 1, COLS.index(c)) for c, n in found]


def check_scan(board, p, text):
    """檢查「理由」之前列出雙方威脅的那兩行。正確回傳 None，否則回傳錯誤訊息。"""
    lines = text.strip().splitlines()
    if len(lines) != 2:
        return "威脅列表必須剛好兩行"
    for line, who, x in zip(lines, ("我方", "對手"), (p, other(p)), strict=True):
        m = SCAN.fullmatch(line.strip())
        if not m or m.group(1) != who or m.group(2) != SIDE[x]:
            return "威脅列表的格式或顏色錯誤"
        threats = board.threats(x)
        if not threats:
            if m.group(3) != "無":
                return f"{who}沒有威脅，卻列出了威脅"
            continue
        groups = [cells_in(g) for g in re.findall(r"（([^）]*)）", m.group(3))]
        found = set()
        for g in groups:
            # 這一組棋子必須都是 x 的，而且全部落在同一個威脅視窗裡
            w = next((w for w in threats if set(g) <= set(w)), None)
            if not g or w is None or any(board.get(c) != x for c in g):
                return f"{who}列出的威脅不是真的威脅"
            found.add(line_of(w))
        if len(groups) != len(found) or found != {line_of(w) for w in threats}:
            return f"{who}的威脅條數不對"
    return None


def position_kind(board, p, need, label=None):
    """由局面決定這一手應該是哪一種；沒有威脅的局面要靠 label（force 或 quiet）。"""
    if need == 1:
        return "first"
    if board.threats(p):
        return "win"
    if board.threats(other(p)):
        return "block"
    return label


def check_row(row):
    """檢查一筆資料，回傳（著手種類, 錯誤訊息或 None）。"""
    board, p, need = parse_prompt(row["prompt"])
    q = other(p)
    answer = row["completion"].replace("<|im_end|>", "")
    head, _, body = answer.rpartition("理由：")
    reason = body.split("落子")[0]
    cells = parse_move(answer)
    if head.strip():
        err = check_scan(board, p, head)
        if err:
            return "?", err

    if board.to_move() != p or board.stones_this_turn() != need:
        return "?", "輪到的人或子數與棋盤不符"
    err = check_legal(board, cells, need)
    if err:
        return "?", err

    kind = position_kind(board, p, need, row.get("kind"))
    if kind is None:
        return "?", "沒有威脅的局面必須標明種類"
    if "kind" in row and row["kind"] != kind:
        return kind, f"標示為 {row['kind']}，但局面是 {kind}"

    if kind == "win" and not win_solved(board, p, cells):
        return kind, "沒有連成六子"
    if kind == "block" and not block_solved(board, p, cells):
        return kind, "沒有擋住所有威脅"
    if kind == "force" and not is_forcing(board, p, cells):
        return kind, "對手 2 子擋得住"
    if kind == "quiet" and forcing_moves(board, p, first=True):
        return kind, "有必勝手卻沒有下"

    # 理由裡括號內列出的棋子：屬於誰、數量對不對
    after = board.copy()
    for x in cells:
        after.put(x, p)
    owner = q if kind == "block" else p
    for count, listed in re.findall(r"已有(.)子（([^）]*)）", reason):
        if NUMBER[count] != len(cells_in(listed)):
            return kind, "理由裡的子數與列出的棋子數不同"
    for listed in re.findall(r"（([^）]*)）", reason):
        if any(after.get(x) != owner for x in cells_in(listed)):
            return kind, "理由裡列出的棋子不在棋盤上，或不是那一方的"
    # 理由提到要下的點，必須就是實際的著手
    said = [x for x in cells_in(re.sub(r"（[^）]*）", "", reason))]
    if any(x not in cells for x in said):
        return kind, "理由提到的落點和實際著手不同"
    return kind, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="含 train.jsonl 與 valid.jsonl 的資料夾")
    a = ap.parse_args()

    bad = 0
    for split in ("train", "valid"):
        with open(f"{a.data}/{split}.jsonl") as f:
            rows = [json.loads(line) for line in f]
        kinds = collections.Counter()
        for i, row in enumerate(rows):
            kind, err = check_row(row)
            kinds[kind] += 1
            if err:
                bad += 1
                print(f"  {split} 第 {i + 1} 筆：{err}")
        counts = "、".join(f"{k} {n}" for k, n in sorted(kinds.items()))
        print(f"{split}: {len(rows)} 筆（{counts}）")
    if bad:
        sys.exit(f"發現 {bad} 筆有問題")
    print("通過：每一筆的著手都合法，而且符合當時的局面")


if __name__ == "__main__":
    main()
