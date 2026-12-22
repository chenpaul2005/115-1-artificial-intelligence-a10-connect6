"""用固定測試題組評估模型（未微調，或加上微調後的 adapter）。

每一題把模型的回答解析成著手，檢查是否合法、是否解出，並記錄回答時間。
mlx-lm 的 generate 預設不做隨機取樣（每次都選機率最高的字），所以同一個模型
重跑會得到相同的回答。

執行（在 Project/ 內；需要約 16 GB 記憶體）：
    python -m connect6.evaluate --fmt list --subset pilot40 \
        --adapter-path connect6_pilot/finetune/adapters/list4 \
        --out results/connect6/list4_pilot40.jsonl
不給 --adapter-path 就是評估未微調的模型。預設用 test_v1；要評估新題型時加上
--test data/connect6/test_v2.jsonl。

注意 --max-tokens：微調後的模型回答很短，150 就夠。未微調的模型會先寫一大段
分析才作答，150 會在作答前就被截斷（每一題都變成「沒有作答」），要用試驗時的
設定 --max-tokens 1000。
"""

import argparse
import json
import os
import time

import mlx.core as mx
from mlx_lm import generate, load

from .paths import MODEL_4BIT, TEST_SET
from .prompts import FORMATS, build_prompt
from .puzzles import TYPES, is_solved, load_puzzles
from .rules import check_legal, name, parse_move


def summarize(rows):
    """各題型的解出題數與違規題數。"""
    lines = []
    for kind in TYPES:
        part = [r for r in rows if r["type"] == kind]
        if part:
            solved = sum(r["solved"] for r in part)
            lines.append(f"{kind} {solved}/{len(part)}")
    illegal = sum(r["illegal"] is not None for r in rows)
    solved = sum(r["solved"] for r in rows)
    return f"{'  '.join(lines)}  illegal {illegal}/{len(rows)}  solved {solved}/{len(rows)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_4BIT)
    ap.add_argument("--adapter-path", help="微調後的 adapter 資料夾；不給就評估未微調的模型")
    ap.add_argument("--fmt", choices=FORMATS, default="list", help="棋盤呈現方式")
    ap.add_argument("--test", default=TEST_SET)
    ap.add_argument("--subset", default="all", help="只評估某個來源：pilot40、new、v2（預設全部）")
    ap.add_argument(
        "--max-tokens", type=int, default=150, help="回答長度上限；未微調的模型請用 1000"
    )
    ap.add_argument("--out", required=True, help="每題結果的輸出檔（.jsonl）")
    a = ap.parse_args()

    print("settings:", json.dumps(vars(a), ensure_ascii=False), flush=True)  # 記錄這次評估的設定
    puzzles = load_puzzles(a.test)
    if a.subset != "all":
        puzzles = [pz for pz in puzzles if pz["source"] == a.subset]

    model, tok = load(a.model, adapter_path=a.adapter_path)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows = []
    t0 = time.time()
    with open(a.out, "w") as f:
        for pz in puzzles:
            b, p = pz["board"], pz["player"]
            t = time.time()
            prompt = build_prompt(a.fmt, b, p, 2, None, think=False)
            text = generate(model, tok, prompt, max_tokens=a.max_tokens)
            cells = parse_move(text)
            err = check_legal(b, cells, 2)
            ok = err is None and is_solved(pz, cells)
            row = {
                "id": pz["id"],
                "source": pz["source"],
                "type": pz["type"],
                "move": [name(x) for x in cells],
                "illegal": err,
                "solved": ok,
                "seconds": round(time.time() - t, 1),
                "output": text,
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            mark = "SOLVED" if ok else "-"
            print(f"{row['id']} {row['type']} {row['move']} {err or ''} {mark} {row['seconds']} s")

    print(summarize(rows))
    print(f"total {time.time() - t0:.0f} s, peak memory {mx.get_peak_memory() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
