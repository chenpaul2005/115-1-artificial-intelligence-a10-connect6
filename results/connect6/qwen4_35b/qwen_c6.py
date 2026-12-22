"""Side test: untuned Qwen4-35B-A3B (unsloth MLX 4-bit, served by Unsloth Desktop) at Connect6 puzzles.

Reuses the A10 project's own prompt, parser, legality check and puzzles, unchanged.
No extra prompting: system = project RULES, user = project list-format board text.
Results here: test_v1/test_v2 .jsonl/.log (first 10 puzzles per type, max_tokens 32768,
Unsloth defaults: thinking on, reasoning effort high, temperature 1.0).

  python -I qwen_c6.py puzzles --base-url http://127.0.0.1:8888/v1 \
      --model unsloth/Qwen4-35B-A3B-MLX-4bit --api-key-file KEYFILE \
      --test data/connect6/test_v1.jsonl --per-type 10 --max-tokens 32768 --out test_v1.jsonl
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

from connect6.play import PLAYERS, play_game  # noqa: E402
from connect6.prompts import RULES, build_prompt_list  # noqa: E402
from connect6.puzzles import TYPES, is_solved, load_puzzles  # noqa: E402
from connect6.rules import BLACK, WHITE, check_legal, name, parse_move  # noqa: E402

A = None  # parsed args
AUTH = {}  # Authorization header, filled from --api-key-file


def ask(board, p, need, last):
    """One model call. Returns (cells, info dict)."""
    prompt = build_prompt_list(board, p, need, last)
    user = prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
    body = {
        "model": A.model,
        "messages": [{"role": "system", "content": RULES}, {"role": "user", "content": user}],
        "max_tokens": A.max_tokens,
    }
    req = urllib.request.Request(
        A.base_url + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **AUTH},
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    cells = parse_move(content)
    info = {
        "seconds": round(time.time() - t, 1),
        "finish": d["choices"][0].get("finish_reason"),
        "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
        "reasoning_chars": len(reasoning),
        "content": content,
        "reasoning_tail": reasoning[-1500:],
    }
    return cells, info


def run_puzzles():
    pz_all = load_puzzles(A.test)
    pzs = []
    for kind in TYPES:
        part = [pz for pz in pz_all if pz["type"] == kind]
        pzs += part[: A.per_type] if A.per_type else part

    def one(pz):
        cells, info = ask(pz["board"], pz["player"], 2, None)
        err = check_legal(pz["board"], cells, 2)
        ok = err is None and is_solved(pz, cells)
        row = {"id": pz["id"], "type": pz["type"], "move": [name(x) for x in cells],
               "illegal": err, "solved": ok, **info}
        print(f"{row['id']} {row['type']} {row['move']} {err or ''} {'SOLVED' if ok else '-'} "
              f"{info['seconds']}s {info['completion_tokens']}tok {info['finish']}", flush=True)
        return row

    with ThreadPoolExecutor(A.workers) as ex:
        rows = list(ex.map(one, pzs))
    with open(A.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for kind in TYPES:
        part = [r for r in rows if r["type"] == kind]
        if part:
            print(f"{kind}: {sum(r['solved'] for r in part)}/{len(part)} solved, "
                  f"{sum(r['illegal'] is not None for r in part)} illegal")
    print(f"total {sum(r['solved'] for r in rows)}/{len(rows)}")


def run_games():
    jobs = [(opp, g) for opp in A.opp for g in range(A.games)]

    def one(job):
        opp, g = job
        rng = random.Random(1000 + g)
        calls = []

        def llm(board, p, need, last, rng):
            cells, info = ask(board, p, need, last)
            info["move"] = [name(x) for x in cells]
            info["illegal"] = check_legal(board, cells, need)
            calls.append(info)
            return cells

        llm_color = BLACK if g % 2 == 0 else WHITE
        black, white = (llm, PLAYERS[opp]) if llm_color == BLACK else (PLAYERS[opp], llm)
        result, record = play_game(black, white, rng)
        outcome = "draw" if result is None else ("win" if result == llm_color else "loss")
        how = "illegal move" if calls and calls[-1]["illegal"] and outcome == "loss" else "six" if result else "80-turn cap"
        row = {"opp": opp, "game": g, "llm_color": "X" if llm_color == BLACK else "O",
               "outcome": outcome, "how": how, "turns": len(record), "llm_calls": calls,
               "moves": [[name(x) for x in c] for _, c, _, _ in record]}
        print(f"vs {opp} g{g} ({row['llm_color']}): {outcome} by {how} after {len(record)} turns; "
              f"{len(calls)} LLM moves, avg {sum(c['seconds'] for c in calls) / max(1, len(calls)):.0f}s",
              flush=True)
        return row

    with ThreadPoolExecutor(A.workers) as ex:
        rows = list(ex.map(one, jobs))
    with open(A.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for opp in A.opp:
        part = [r for r in rows if r["opp"] == opp]
        w = sum(r["outcome"] == "win" for r in part)
        lo = sum(r["outcome"] == "loss" for r in part)
        il = sum(r["how"] == "illegal move" for r in part)
        print(f"vs {opp}: {w}W {lo}L {len(part) - w - lo}D ({il} losses by illegal move)")


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["puzzles", "games"])
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--model", default="qwen4-35b")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", default="data/connect6/test_v1.jsonl")
    ap.add_argument("--per-type", type=int, default=0, help="first N puzzles per type (0 = all)")
    ap.add_argument("--opp", nargs="+", default=["random", "heuristic"])
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--api-key-file", help="file holding the server's API key (never printed)")
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    if A.api_key_file:
        AUTH["Authorization"] = "Bearer " + open(A.api_key_file).read().strip()
    print("settings:", json.dumps(vars(A)), flush=True)
    run_puzzles() if A.mode == "puzzles" else run_games()


if __name__ == "__main__":
    main()
