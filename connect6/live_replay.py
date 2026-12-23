"""把保存的 V5 紀錄整理成網站要播放的資料，並產生不需要伺服器的備援網頁。

執行（在 Project/ 內，不載入模型）：
    .venv-mlx/bin/python -B -m connect6.live_replay
會在 Project/ 產生 A10_Replay.html，用瀏覽器直接開啟就能播放。

每一手都重新檢查：規則、模型提案、提示詞的雜湊值、決策結果與終局連線。
只要有一項和原始紀錄不同就停止，不會產生內容錯誤的備援檔。
"""

import json
import os
from pathlib import Path

from . import make_v42
from .demo import winner_of
from .eval_v43 import decision
from .eval_v44 import key as prompt_key
from .rules import BLACK, COLS, WHITE, Board, check_legal

RESULTS = Path("results/connect6/v5")
# 未微調模型的公平對照（見 eval_base_fair.py）。A 是只限制合法座標、不由程式改下的模式
BASE_RESULTS = Path("results/connect6/base_fair")
BASE, BASE_TOKENS = "A", 1000
TESTS = ("test_v1.jsonl", "test_v2.jsonl")
OUTPUT = Path("A10_Replay.html")
OPPONENT = {"heuristic": "規則程式", "search": "搜尋程式"}
# 選用的棋譜（模式、對手、編號）與講解重點。手數從 1 開始。
GAMES = {
    ("V5-assisted", "search", 1): {
        "title": "V5＋軍師 打敗搜尋程式",
        "start": 11,
        "final": (["D5", "F7"], ["D5", "E6", "F7", "G8", "H9", "I10"]),
        "notes": {
            11: "輪到 V5 了。按「下一手」看它怎麼贏。",
            12: "V5 開始進攻，黑棋這次 2 顆都要用來防守。",
            14: "黑棋下 2 顆也擋不完了！",
            16: "V5 沿著斜線，從 D5 到 I10 連成 6 顆。",
        },
    },
    ("V5", "heuristic", 28): {
        "title": "V5 單獨 打敗規則程式",
        "start": 10,
        "final": (["K4", "K5"], ["K4", "K5", "K6", "K7", "K8", "K9"]),
        "notes": {
            10: "兩邊都快贏了！現在輪到 V5。",
            11: "搶先連成 6 顆。V5 單獨對規則程式 40 盤，只贏了這一盤。",
        },
    },
}


def to_cell(text):
    return int(text[1:]) - 1, COLS.index(text[0])


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def rebuild(game, plan):
    """重播一盤保存的對局，逐手核對後整理成網站的格式。"""
    from .live_demo import explain  # 與現場對局使用同一套欄位

    us = BLACK if game["color"] == "black" else WHITE
    board, last, answers, turns = Board(), None, iter(game["llm"]), []
    for i, names in enumerate(game["moves"]):
        p, need = board.to_move(), board.stones_this_turn()
        cells = [to_cell(x) for x in names]
        assert check_legal(board, cells, need) is None, (game["id"], i + 1)
        turn = {"side": "black" if p == BLACK else "white", "cells": names}
        if i < 2:
            turn["by"] = "opening"  # 評測時隨機產生的開局
        elif p != us:
            turn["by"] = "opponent"
        else:
            saved = next(answers)
            prompt = make_v42.build_prompt(board, p, need, last)
            assert prompt_key(prompt) == saved["prompt_sha256"], (game["id"], i + 1)
            result = decision(board, p, saved, game["mode"])
            for field in ("proposal", "move", "override"):
                assert result[field] == saved[field], (game["id"], i + 1, field)
            assert result["move"] == names
            # 沿用相同局面的回答時，紀錄中的時間不是生成時間
            seconds = None if saved["reused"] else saved["seconds"]
            turn |= {"by": "v5", "info": explain(result, saved) | {"seconds": seconds}}
        for x in cells:
            board.put(x, p)
        last = cells
        turns.append(turn)
        assert (winner_of(board)[0] is not None) == (i == len(game["moves"]) - 1)
    assert next(answers, None) is None
    winner, line = winner_of(board)
    move, six = plan["final"]
    assert winner == us and set(turns[-1]["cells"]) == set(move) and set(line) == set(six)
    return {
        "id": f"{game['mode']} / {game['opp']} / {game['game']}",
        "title": plan["title"],
        "mode": game["mode"],
        "opponent": OPPONENT[game["opp"]],
        "side": game["color"],
        "start": plan["start"],
        "notes": plan["notes"],
        "turns": turns,
        "winner": game["color"],
        "line": line,
    }


def load():
    """讀取選用的棋譜與兩題保存的回答。全部只讀，不修改評測結果。"""
    from .live_demo import PUZZLES

    found = {}
    for game in read(RESULTS / "games.jsonl"):
        key = (game["mode"], game["opp"], game["game"])
        if key in GAMES:
            found[key] = rebuild(game, GAMES[key])
    # 第一列是評測設定，沒有 id
    v5, base = (
        {d["id"]: d for test in TESTS for d in read(folder / test) if "id" in d}
        for folder in (RESULTS, BASE_RESULTS)
    )
    assert set(found) == set(GAMES) and set(PUZZLES) <= set(v5)
    assert set(v5) == set(base) and len(v5) == 500  # 兩邊必須是同一批題目
    totals = {
        mode: sum(d[mode]["solved"] for d in rows.values())
        for mode, rows in ((BASE, base), ("V5", v5), ("V5-assisted", v5))
    }
    return {
        "games": [found[key] for key in GAMES],
        "answers": {key: v5[key] for key in PUZZLES},
        "before": {key: base[key] for key in PUZZLES},
        "totals": totals | {"count": len(v5)},
    }


def build():
    """把樣式、程式與資料全部放進同一個 HTML。"""
    from .live_demo import HERE, PUZZLES, Demo

    demo = Demo()
    data = {
        "games": demo.replays["games"],
        "puzzles": {key: demo.puzzle(key) for key in PUZZLES},
        "recorded": {key: demo.recorded(key) for key in PUZZLES},
    }
    # 避免資料中的 </script> 提前結束標籤
    text = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = (HERE / "live_demo.html").read_text()
    parts = {
        '<link rel="stylesheet" href="/live_demo.css">': (
            f"<style>\n{(HERE / 'live_demo.css').read_text()}</style>"
        ),
        '<script src="/live_demo.js"></script>': (
            f"<script>window.A10_DATA = {text};</script>\n"
            f"<script>\n{(HERE / 'live_demo.js').read_text()}</script>"
        ),
    }
    for tag, content in parts.items():
        assert page.count(tag) == 1
        page = page.replace(tag, content)
    return page


def main():
    os.chdir(Path(__file__).resolve().parent.parent)
    page = build()
    OUTPUT.write_text(page)
    print(f"已產生 {OUTPUT}（{len(page.encode()) / 1024:.0f} KB），兩盤棋譜與兩題紀錄核對無誤")


if __name__ == "__main__":
    main()
