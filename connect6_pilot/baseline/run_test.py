"""基礎模型（未微調）六子棋測試：戰術題與實戰對局。"""

import argparse
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import connect6 as c

URL = "http://localhost:1234/v1/completions"
COLOR = {c.BLACK: "黑棋（X）", c.WHITE: "白棋（O）"}
RULES = (
    "你正在下六子棋（Connect6）。規則：19×19 棋盤，黑棋先下。黑棋第一手只下 1 子，"
    "之後雙方每回合各下 2 子。先在橫、直或斜線上連成 6 子（或更多）者獲勝。"
    "只能下在空點（.）。座標格式為欄字母＋列數字，例如 J10。"
)
LOW = (
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly "
    "to the conclusion without unnecessary elaboration.\n\n"
)


def build_prompt(board, p, need, last, think):
    last_txt = "、".join(c.name(x) for x in last) if last else "（無）"
    user = (
        f"{board.render()}\n\n你執{COLOR[p]}。對手上一手：{last_txt}。"
        f"這一手你要下 {need} 子。\n"
        f"請在最後一行用這個格式回答：落子：{'K10 L11' if need == 2 else 'J10'}"
    )
    system = (LOW if think else "") + RULES
    prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n<think>\n" + ("" if think else "\n</think>\n\n")
    return prompt


def ask(model, prompt, think):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 8000 if think else 1500,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "stop": ["<|im_end|>"],
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    text = r["choices"][0]["text"]
    answer = text.split("</think>", 1)[1] if "</think>" in text else ("" if think else text)
    truncated = r["choices"][0].get("finish_reason") == "length"
    return text, answer, r["usage"]["completion_tokens"], time.time() - t, truncated


def solve_puzzle(args):
    model, pz, think, idx = args
    b, p = pz["board"], pz["player"]
    text, answer, ntok, secs, truncated = ask(model, build_prompt(b, p, 2, None, think), think)
    cells = c.parse_move(answer)
    err = c.check_legal(b, cells, 2)
    check = c.win_solved if pz["type"] == "win" else c.block_solved
    ok = err is None and check(b, p, cells)
    return {
        "id": idx, "type": pz["type"], "think": think, "player": p,
        "board": b.render(), "move": [c.name(x) for x in cells], "illegal": err,
        "solved": ok, "truncated": truncated, "tokens": ntok, "seconds": round(secs, 1), "output": text,
    }


def play_game(args):
    model, opponent, llm_color, seed, max_turns = args
    rng = random.Random(seed)
    b, p, last = c.Board(), c.BLACK, None
    log = {"opponent": opponent, "llm_color": llm_color, "turns": [], "illegal": 0, "llm_turns": 0}
    for _ in range(max_turns):
        need = b.stones_this_turn()
        if p == llm_color:
            text, answer, ntok, secs, _ = ask(model, build_prompt(b, p, need, last, False), False)
            cells = c.parse_move(answer)
            err = c.check_legal(b, cells, need)
            log["llm_turns"] += 1
            if err:  # 違規就改成隨機合法著手，並記錄下來
                log["illegal"] += 1
                cells = c.random_move(b, need, rng)
            log["turns"].append({"who": "llm", "move": [c.name(x) for x in cells], "illegal": err,
                                 "answer": answer[-300:]})
        else:
            cells = c.bot_move(b, p, need, rng) if opponent == "bot" else c.random_move(b, need, rng)
            log["turns"].append({"who": opponent, "move": [c.name(x) for x in cells]})
        for x in cells:
            b.put(x, p)
        if b.has_six(p):
            log["winner"] = "llm" if p == llm_color else opponent
            break
        last, p = cells, c.other(p)
    else:
        log["winner"] = "draw(turn cap)"
    log["final_board"] = b.render()
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen-base-8bit")
    ap.add_argument("--mode", choices=["puzzles", "games"], required=True)
    ap.add_argument("--n", type=int, default=30, help="每種戰術題的題數")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    if a.mode == "puzzles":
        rng = random.Random(2026)  # 固定題目：思考／不思考用同一批題
        puzzles = [c.make_win_puzzle(rng) for _ in range(a.n)] + [c.make_block_puzzle(rng) for _ in range(a.n)]
        rand_rates = [c.random_solve_rate(pz, random.Random(i)) for i, pz in enumerate(puzzles)]
        jobs = [(a.model, pz, a.think, i) for i, pz in enumerate(puzzles)]
        with ThreadPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
            for res in ex.map(solve_puzzle, jobs):
                res["random_rate"] = rand_rates[res["id"]]
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                print(res["id"], res["type"], res["move"], res["illegal"] or "", "SOLVED" if res["solved"] else "-",
                      f'{res["tokens"]}tok {res["seconds"]}s', flush=True)
    else:
        jobs = [(a.model, opp, col, 100 + i, 40)
                for i, (opp, col) in enumerate([("random", c.BLACK), ("random", c.WHITE),
                                                ("bot", c.BLACK), ("bot", c.WHITE)])]
        with ThreadPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
            for g in ex.map(play_game, jobs):
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
                print(g["opponent"], "llm=" + ("黑" if g["llm_color"] == c.BLACK else "白"), "winner:", g["winner"],
                      f'illegal {g["illegal"]}/{g["llm_turns"]}', flush=True)


if __name__ == "__main__":
    main()
