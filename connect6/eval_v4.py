"""以相同的題目與開局評測 V4 系列。每完成一題或一盤就存檔，暫停後可以繼續。"""

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

from . import directional, eval_general, make_v42, occupancy
from .directional import ADAPTER, RESULTS
from .eval_dev import judge
from .make_v31 import read
from .paths import DEV_SET, GENERAL_SET, MODEL_4BIT, TEST_SETS
from .play_llm import OPPONENTS, make_llm_player, one_game, summarize
from .prompts import parse_prompt
from .puzzles import is_solved, load_puzzles
from .rules import check_legal, name, parse_move
from .v3_challenge import CHALLENGE

TOKENS = 300


def ident(row: dict) -> str | tuple:
    return row["id"] if "id" in row else (row["opp"], row["game"])


def evaluate(
    path: Path, items: list, predict: Callable, *, adapter: Path = ADAPTER, **settings
) -> list[dict]:
    """只接續相同設定與題序的檔案。先寫暫存檔，避免中斷留下不完整的紀錄。"""
    settings.update(model=MODEL_4BIT, adapter_path=str(adapter), max_tokens=TOKENS, out=str(path))
    log = path.with_suffix(".log")
    if path.exists():
        with log.open() as f:
            if json.loads(f.readline().removeprefix("settings: ").replace("~", str(Path.home()))) != settings:
                raise ValueError(f"{path} 的推論設定不同")
        rows = read(path)
        if list(map(ident, rows)) != list(map(ident, items[: len(rows)])):
            raise ValueError(f"{path} 的題序不同")
    else:
        rows = []
        log.write_text("settings: " + json.dumps(settings) + "\n")
    print(f"{path}：從已完成的 {len(rows)} 筆繼續", flush=True)
    tmp = path.with_suffix(".tmp")
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    for item in items[len(rows) :]:
        row = predict(item)
        if ident(row) != ident(item):
            raise ValueError("評分結果與題號不符")
        rows.append(row)
        lines.append(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.write_text("".join(lines))
        tmp.replace(path)
        if len(rows) % 20 == 0 or len(rows) == len(items):
            print(time.strftime("%H:%M:%S"), path.stem, f"{len(rows)}/{len(items)}", flush=True)
    return rows


def answer(d: dict, generate: Callable, version=directional) -> dict:
    """三種題組各自沿用原本的輸出格式與計分方式。"""
    if "question" in d:
        prompt = eval_general.build_prompt(d["question"])
    elif "board" in d:
        prompt = version.build_prompt(d["board"], d["player"], 2, None)
    else:
        board, _, _ = parse_prompt(d["prompt"])
        prompt = version.extend(d["prompt"], board)

    t = time.monotonic()
    output = generate(prompt)
    row = dict(id=d["id"], output=output, seconds=round(time.monotonic() - t, 1))
    if "question" in d:
        return row | dict(
            category=d["category"],
            correct=eval_general.is_correct(output, d["answers"]),
            has_answer_line=any("答案" in line for line in output.splitlines()),
        )
    if "board" in d:
        cells = parse_move(output)
        err = check_legal(d["board"], cells, 2)
        ok = err is None and is_solved(d, cells)
        row["source"] = d["source"]
    else:
        cells, err, ok, scan = judge(d, output)
        row.update(kind=d["kind"], scan_ok=scan)
    return row | dict(type=d["type"], move=list(map(name, cells)), illegal=err, solved=ok)


def main() -> None:
    from mlx_lm import generate, load

    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--v41", action="store_true", help="使用 V4.1 的模型與局面表示法")
    mode.add_argument("--v42", action="store_true", help="使用 V4.2 的模型與局面表示法")
    args = ap.parse_args()
    version = make_v42 if args.v42 else occupancy if args.v41 else directional
    fmt = "directional" if version is directional else version.FORMAT
    model, tok = load(MODEL_4BIT, adapter_path=str(version.ADAPTER))

    def predict(d: dict) -> dict:
        return answer(d, lambda prompt: generate(model, tok, prompt, max_tokens=TOKENS), version)

    for suffix, test in zip(("all", "v2"), TEST_SETS, strict=True):
        evaluate(
            RESULTS / f"{version.MODEL}_{suffix}.jsonl",
            load_puzzles(test),
            predict,
            test=test,
            fmt=fmt,
            adapter=version.ADAPTER,
            subset="all",
        )
    # 輪流更換對手，若中斷，三組對局的樣本數最多差一盤。
    log = []
    player = make_llm_player(model, tok, log, TOKENS, prompt_fn=version.build_prompt)
    games = [dict(opp=opp, game=g) for g in range(40) for opp in OPPONENTS]
    rows = evaluate(
        RESULTS / f"games_{version.MODEL}.jsonl",
        games,
        lambda d: one_game(player, log, d["opp"], d["game"], seed=0),
        games=40,
        seed=0,
        opp=list(OPPONENTS),
        fmt=fmt,
        adapter=version.ADAPTER,
    )
    print(summarize(rows))
    evaluate(
        Path("results/general") / f"{version.MODEL}.jsonl",
        read(Path(GENERAL_SET)),
        predict,
        questions=GENERAL_SET,
        adapter=version.ADAPTER,
    )
    for prefix, path in (("dev", Path(DEV_SET)), ("early_v3", CHALLENGE)):
        evaluate(
            RESULTS / f"{prefix}_{version.MODEL}.jsonl",
            read(path),
            predict,
            data=str(path),
            fmt=fmt,
            adapter=version.ADAPTER,
        )


if __name__ == "__main__":
    main()
