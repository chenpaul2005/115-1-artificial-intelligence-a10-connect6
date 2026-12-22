"""檢查訓練資料、驗證資料與測試題組之間有沒有重複的局面。

做法：從資料檔的提示詞還原棋盤，以「輪到誰＋整個棋盤」當作一個局面，
再和測試題組（預設 test_v1 與 test_v2）逐一比對；兩種棋盤呈現方式都適用。
只要訓練或驗證資料裡出現測試題的局面，就以錯誤結束（測試結果會被高估）。
重複的定義是「完全相同的局面」，不包含旋轉或鏡射後相同的局面。

執行（在 Project/ 內）：
    python -m connect6.check_overlap --data data/connect6/sft_list_400
"""

import argparse
import json
import os
import sys

from .paths import TEST_SETS
from .prompts import parse_prompt
from .puzzles import load_puzzles, position_key


def read_positions(path):
    """資料檔每一筆的局面（由提示詞還原）。"""
    keys = []
    with open(path) as f:
        for line in f:
            board, p, _ = parse_prompt(json.loads(line)["prompt"])
            keys.append(position_key({"board": board, "player": p}))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="含 train.jsonl 與 valid.jsonl 的資料夾")
    ap.add_argument("--test", nargs="+", default=list(TEST_SETS), help="測試題組檔案（可多個）")
    a = ap.parse_args()

    tests = [path for path in a.test if os.path.exists(path)]
    test = [position_key(pz) for path in tests for pz in load_puzzles(path)]
    train = read_positions(f"{a.data}/train.jsonl")
    valid = read_positions(f"{a.data}/valid.jsonl")

    counts = {
        "測試題組內部重複": len(test) - len(set(test)),
        "訓練資料內部重複": len(train) - len(set(train)),
        "訓練 ∩ 驗證": len(set(train) & set(valid)),
        "訓練 ∩ 測試": len(set(train) & set(test)),
        "驗證 ∩ 測試": len(set(valid) & set(test)),
    }
    print(f"訓練 {len(train)} 筆、驗證 {len(valid)} 筆、測試 {len(test)} 題（{'、'.join(tests)}）")
    for label, n in counts.items():
        print(f"  {label}：{n}")
    if any(counts.values()):
        sys.exit("發現重複的局面")
    print("通過：訓練、驗證與測試之間沒有重複的局面")


if __name__ == "__main__":
    main()
