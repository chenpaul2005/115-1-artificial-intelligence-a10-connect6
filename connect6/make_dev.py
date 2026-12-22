"""產生開發題組 dev_v2：調整資料（例如標準回答的寫法）時，用它來比較哪一種比較好。

為什麼不直接用測試題組：如果每改一次資料就看測試題組的分數、再決定怎麼改，
等於照著考題調整，最後報告的成績會偏高。所以測試題組只用來報告最後的成績，
過程中的比較都用這一份。

內容和 v2 訓練資料相同的組成（每 20 筆＝五種戰術題各 3 筆＋對局局面 5 筆），
用不同的 seed，並排除兩份測試題組與所有 v2 訓練、驗證資料出現過的局面。
每一筆是 {"id", "prompt", "completion"（搜尋程式的答案）, "type", "kind"}。

執行（在 Project/ 內；不需要模型）：
    python -m connect6.make_dev
"""

import argparse

from .check_overlap import read_positions
from .make_data import make_v2, write
from .paths import DATA_DIR, DEV_SET, TEST_SETS
from .puzzles import load_puzzles, position_key

DEV_SEED = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--train", default=f"{DATA_DIR}/sft_list_v2_10000", help="要排除的訓練資料夾")
    ap.add_argument("--out", default=DEV_SET)
    a = ap.parse_args()

    exclude = {position_key(pz) for path in TEST_SETS for pz in load_puzzles(path)}
    for split in ("train", "valid"):
        exclude |= set(read_positions(f"{a.train}/{split}.jsonl"))
    before = len(exclude)
    rows, skipped = make_v2(a.n, DEV_SEED, "list", exclude)
    rows = [{"id": f"d{i + 1:03d}"} | row for i, row in enumerate(rows)]
    write(a.out, rows)
    print(f"dev: {len(rows)} 筆（排除 {before} 個已出現的局面，跳過重複 {skipped}）→ {a.out}")


if __name__ == "__main__":
    main()
