"""建立 V2、V3 共用的小型開局題組。只評估，不參與訓練或選擇存檔。"""

import json
import random

from .make_v3 import DATA, OUT, example, key, parse_prompt, reserved, sample_game, write

CHALLENGE = DATA / "early_v3.jsonl"


def main() -> None:
    if CHALLENGE.exists():
        raise SystemExit(f"已存在，停止以免覆寫：{CHALLENGE}")
    seen = reserved()
    for folder in (DATA / "sft_list_v2scan_2000", OUT):
        for line in (folder / "train.jsonl").read_text().splitlines():
            b, p, _ = parse_prompt(json.loads(line)["prompt"])
            seen.add(key(b, p))
    rng = random.Random(9331)
    rows = []
    # 除了斜線，也測橫直線與沒有威脅的局面，檢查是否過度偏向防守。
    for group, n in (("diagonal", 100), ("straight", 50), ("opening", 50)):
        for _ in range(n):
            while True:
                ex = sample_game(group, rng)
                if ex is not None:
                    pos = key(ex["board"], ex["player"])
                    if pos not in seen:
                        break
            seen.add(pos)
            row = example(ex, group)
            rows.append(row | {"id": f"e{len(rows) + 1:03d}", "type": group})
    write(CHALLENGE, rows)
    print(f"{len(rows)} 筆 → {CHALLENGE}")


if __name__ == "__main__":
    main()
