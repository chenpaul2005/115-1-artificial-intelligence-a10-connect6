"""未微調模型的公平對照：和 V5 單獨上場使用相同的提示詞、合法座標限制與 500 題。

只讀取基礎模型，不載入任何微調權重，也不訓練。
未微調的模型說明較長，所以回答上限是 1,000 token（V5 是 300）。
在 Project/ 執行，中斷後用同一個指令就會從上次完成的題目繼續：
    caffeinate -i .venv-mlx/bin/python -B -u -m connect6.eval_base_fair
"""

import argparse
from pathlib import Path

from . import eval_v4, make_v42
from .constrained import decoder
from .directional import RESULTS
from .eval_v43 import question
from .paths import MODEL_4BIT, TEST_SETS
from .puzzles import load_puzzles

OUT = RESULTS / "base_fair"
LIMIT = 1000
MODE = "A"  # 只限制合法座標，不由程式改下


def main() -> None:
    from mlx_lm import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--first", type=int, help="每份題組只做前幾題（試跑用）")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    eval_v4.TOKENS = LIMIT  # 讓紀錄檔寫下實際的回答上限
    model, tok = load(MODEL_4BIT)
    predict = decoder(model, tok, LIMIT)
    total = {}
    for stem, path in zip(("test_v1", "test_v2"), TEST_SETS, strict=True):
        rows = eval_v4.evaluate(
            a.out / f"{stem}.jsonl",
            load_puzzles(path)[: a.first],
            lambda d: question(d, predict, (MODE,)),
            adapter="none",
            data=path,
            fmt=make_v42.FORMAT,
            modes=[MODE],
        )
        for r in rows:
            solved, count, forced = total.get(r["type"], (0, 0, 0))
            total[r["type"]] = (
                solved + r[MODE]["solved"],
                count + 1,
                forced + (r["forced_line"] is not None),
            )
    for kind, (solved, count, forced) in total.items():
        print(f"{kind} {solved}/{count}（{forced} 題由程式補上落子格式）")
    print(f"合計 {sum(x[0] for x in total.values())}/{sum(x[1] for x in total.values())}")


if __name__ == "__main__":
    main()
