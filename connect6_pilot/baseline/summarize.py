import json, random, sys
import connect6 as c

def bot_on_puzzles(n):
    rng = random.Random(2026)
    pz = [c.make_win_puzzle(rng) for _ in range(n)] + [c.make_block_puzzle(rng) for _ in range(n)]
    out = {"win": 0, "block": 0}
    for p in pz:
        mv = c.bot_move(p["board"], p["player"], 2, random.Random(0))
        chk = c.win_solved if p["type"] == "win" else c.block_solved
        out[p["type"]] += chk(p["board"], p["player"], mv)
    return out, n

def puzzles(path):
    rows = [json.loads(l) for l in open(path)]
    for t in ("win", "block"):
        r = [x for x in rows if x["type"] == t]
        if not r: continue
        solved = sum(x["solved"] for x in r)
        illegal = sum(x["illegal"] is not None for x in r)
        trunc = sum(x["truncated"] for x in r)
        rand = sum(x["random_rate"] for x in r) / len(r)
        tok = sum(x["tokens"] for x in r) / len(r)
        print(f"  {t:5}: solved {solved}/{len(r)}  illegal/no-answer {illegal}  truncated {trunc}  "
              f"random-move solve rate {rand:.2%}  avg tokens {tok:.0f}")

if __name__ == "__main__":
    for n in (20, 6):
        print("heuristic bot on first", n, "of each:", *bot_on_puzzles(n))
    for f in sys.argv[1:]:
        print(f); puzzles(f)
