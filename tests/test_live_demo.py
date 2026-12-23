"""新版 Demo 網站的測試。不載入模型，用固定回答與計數器代替。

執行（在 Project/ 內）：
    .venv-mlx/bin/python -B -m unittest discover -s tests -p 'test_live_demo.py'
"""

import json
import os
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)

from connect6 import live_demo, live_replay  # noqa: E402
from connect6.live_demo import BadRequest, Demo, Worker, explain, rebuild  # noqa: E402
from connect6.rules import N, name  # noqa: E402


class Predictor:
    """固定回答，並記錄被呼叫幾次。"""

    def __init__(self, *moves, changes=(), forced_line=None, delay=0):
        self.moves, self.calls, self.delay = list(moves), 0, delay
        self.extra = {"changes": list(changes), "forced_line": forced_line}

    def __call__(self, prompt, board, need):
        time.sleep(self.delay)
        move = self.moves[min(self.calls, len(self.moves) - 1)]
        self.calls += 1
        return {"output": f"理由：測試。\n落子：{move}", **self.extra}


def turns(*moves):
    """由著手文字組成棋譜，黑白輪流。"""
    return [
        {"side": "white" if i % 2 else "black", "cells": m.split()} for i, m in enumerate(moves)
    ]


def request(history, human="black", mode="V5", **extra):
    return {"game_id": "g", "request_id": "r", "human": human, "mode": mode, "turns": history} | (
        extra
    )


class RulesTest(unittest.TestCase):
    def rejected(self, history, text):
        demo = Demo(Predictor("A1 A2"))
        with self.assertRaisesRegex(BadRequest, text):
            demo.play(request(history))
        self.assertEqual(demo.predict.calls, 0)

    def test_corners_and_column_i(self):
        board, last = rebuild(turns("A1", "S1 A19", "S19 I10", "A10 I1"))
        self.assertEqual([name(x) for x in last], ["A10", "I1"])
        self.assertEqual([name((0, 0)), name((N - 1, N - 1)), name((9, 8))], ["A1", "S19", "I10"])
        self.assertEqual(board.get((9, 0)), 2)

    def test_bad_history_never_reaches_model(self):
        for bad in ("T1", "A0", "S20", "a1", "A01", "K10\n", "１０"):
            self.rejected([{"side": "black", "cells": [bad]}], "座標格式錯誤")
        self.rejected([{"side": "black", "cells": [5]}], "座標格式錯誤")
        self.rejected(turns("J10", "J10 K10"), "J10 已經有棋子")
        self.rejected(turns("J10", "K10 K10"), "重複座標")
        self.rejected(turns("J10 K10"), "座標數量錯誤")
        self.rejected(turns("J10", "K10"), "座標數量錯誤")
        self.rejected([{"side": "white", "cells": ["J10"]}], "應該輪到黑棋")
        for bad in (None, "J10", [1], [{"side": "black"}], [{}] * 200):
            self.rejected(bad, "格式錯誤")
        won = turns("A1", "S1 S3", "B1 C1", "S5 S7", "D1 E1", "S9 S11", "F1 J9", "A9 B9")
        self.rejected(won, "已經結束")

    def test_bad_mode_or_side(self):
        for extra in ({"mode": "V4"}, {"human": "red"}):
            with self.assertRaises(BadRequest):
                Demo(Predictor("A1")).play(request([]) | extra)

    def test_wins_in_four_directions_and_overline(self):
        lines = {
            "橫": "A1 B1 C1 D1 E1 F1",
            "直": "A1 A2 A3 A4 A5 A6",
            "右上": "A1 B2 C3 D4 E5 F6",
            "左上": "S1 R2 Q3 P4 O5 N6",
        }
        white = ["J15 L15", "J17 L17", "J19 L19"]
        for label, text in lines.items():
            c = text.split()
            demo = Demo(Predictor("K10 K11"))
            game = turns(c[0], white[0], f"{c[1]} {c[2]}", white[1], f"{c[3]} {c[4]}", white[2])
            game += [{"side": "black", "cells": [c[5], "J10"]}]
            out = demo.play(request(game))
            self.assertEqual((out["winner"], out["move"]), ("black", None), label)
            self.assertEqual(set(out["line"]), set(c), label)
            self.assertEqual(demo.predict.calls, 0, "人已獲勝就不應該呼叫模型")
        # 一次補上中間兩子，連成八子也算獲勝
        long = turns("A1", white[0], "B1 C1", white[1], "F1 G1", white[2], "H1 J9", "K15 M15")
        out = Demo(Predictor("A1")).validate(
            request([*long, {"side": "black", "cells": ["D1", "E1"]}])
        )
        self.assertEqual((out["winner"], len(out["line"])), ("black", 8))

    def test_full_board_draw(self):
        """用每兩格換色、逐列錯開的排法填滿棋盤，沒有任何一方連成六子。"""
        cells = {1: [], 2: []}
        for r in range(N):
            for c in range(N):
                cells[1 + ((c + 2 * r) // 2 + (r // 4)) % 2].append(name((r, c)))
        # 黑 181 子、白 180 子，把多出的一色移到另一色
        while len(cells[1]) != 181:
            a, b = (1, 2) if len(cells[1]) > 181 else (2, 1)
            cells[b].append(cells[a].pop(len(cells[a]) // 2))
        black, white = cells[1], cells[2]
        history = turns(black[0])
        for i in range(90):
            history += [
                {"side": "white", "cells": white[2 * i : 2 * i + 2]},
                {"side": "black", "cells": black[2 * i + 1 : 2 * i + 3]},
            ]
        demo = Demo(Predictor("A1"))
        out = demo.play(request(history, human="white"))
        self.assertEqual((len(history), out["winner"], out["move"]), (181, "draw", None))
        self.assertEqual(demo.predict.calls, 0)


class DecisionTest(unittest.TestCase):
    # 白棋在第 10 列有四子，黑棋必須防守
    THREAT = turns("A1", "F10 G10", "A3 C1", "H10 I10")

    def play(self, move, mode, **extra):
        demo = Demo(Predictor(move, **extra))
        out = demo.play(request(self.THREAT, human="white", mode=mode))
        self.assertEqual(demo.predict.calls, 1)
        return out

    def test_model_mode_never_overrides(self):
        out = self.play("Q17 Q18", "V5")
        self.assertEqual((out["move"], out["override"]), (["Q17", "Q18"], None))

    def test_assisted_keeps_good_proposal(self):
        out = Demo().recorded("t304")["results"]["V5-assisted"]
        self.assertEqual((out["move"], out["override"]), (out["proposal"], None))

    def test_assisted_override_with_decode_adjustment(self):
        out = self.play("Q17 Q18", "V5-assisted", changes=[[3, 1, 2]], forced_line=3)
        self.assertEqual(out["proposal"], ["Q17", "Q18"])
        self.assertNotEqual(set(out["move"]), {"Q17", "Q18"})
        self.assertIn(out["override"], live_demo.REASONS)
        self.assertTrue(out["reason"] and out["decode_adjusted"] and out["forced_line"])

    def test_reversed_pair_is_not_an_override(self):
        base = {"output": "", "changes": [], "forced_line": None}
        out = explain({"proposal": ["A1", "B2"], "move": ["B2", "A1"], "override": None}, base)
        self.assertIsNone(out["override"])

    def test_every_reason_has_text(self):
        codes = {"win", "block", "force", "prevent", "develop", "attack", "counter", "chain"}
        self.assertEqual(set(live_demo.REASONS), codes)
        saved = set()
        for file in ("games", "test_v1", "test_v2"):
            for row in live_replay.read(live_replay.RESULTS / f"{file}.jsonl"):
                for x in [*row.get("llm", []), row.get("V5-assisted", {})]:
                    saved.add(x.get("override"))
        self.assertLessEqual(saved - {None}, codes)

    def test_opening_uses_one_stone(self):
        for mode in ("V5", "V5-assisted"):
            out = Demo(Predictor("J10")).play(request([], human="white", mode=mode))
            self.assertEqual((out["side"], out["move"]), ("black", ["J10"]))

    def test_illegal_model_output_is_an_error(self):
        with self.assertRaises(ValueError):
            self.play("F10 F11", "V5")


class PuzzleTest(unittest.TestCase):
    def test_saved_scores(self):
        demo = Demo(Predictor("A1"))
        got = {k: demo.recorded(k)["results"] for k in live_demo.PUZZLES}
        self.assertEqual([got["t304"][m]["solved"] for m in live_demo.MODES], [True, True])
        self.assertEqual([got["t404"][m]["solved"] for m in live_demo.MODES], [False, True])
        self.assertEqual(got["t404"]["V5"]["move"], ["N13", "N14"])
        self.assertEqual(got["t404"]["V5"]["picture"]["defense"], ["N10", "N16"])
        self.assertEqual(set(got["t404"]["V5-assisted"]["move"]), {"H12", "N13"})
        self.assertEqual(got["t404"]["V5-assisted"]["picture"]["need"], 3)
        self.assertEqual(demo.predict.calls, 0, "查看紀錄不應該呼叫模型")

    def test_live_compare_generates_once_and_scores_actual_move(self):
        for key, move in (("t304", "A1 A2"), ("t404", "A1 A2"), ("t404", "H12 N13")):
            demo = Demo(Predictor(move))
            out = demo.compare(key)
            self.assertEqual(demo.predict.calls, 1)
            self.assertEqual(out["results"]["V5"]["move"], move.split())
            self.assertEqual(out["results"]["V5"]["solved"], move == "H12 N13")
            self.assertTrue(out["results"]["V5-assisted"]["solved"])
            self.assertFalse(out["recorded"])

    def test_before_tuning_is_a_labelled_record(self):
        demo = Demo(Predictor("K3 M5"))
        for out in (demo.compare("t304"), demo.recorded("t304")):
            self.assertEqual(list(out["results"]), ["A", "V5", "V5-assisted"])
            before = out["results"]["A"]
            self.assertEqual((before["move"], before["solved"]), (["C7", "H12"], False))
            self.assertEqual((before["seconds"], before["token_limit"]), (42.67, 1000))
            self.assertTrue(before["forced_line"])
            self.assertIsNone(before["override"], "微調前的答案不能由程式改下")
            totals = {"A": 194, "V5": 382, "V5-assisted": 500, "count": 500}
            self.assertEqual(out["totals"], totals)
        self.assertFalse(demo.recorded("t404")["results"]["A"]["solved"])
        self.assertEqual(demo.predict.calls, 1, "微調前的答案不應該呼叫模型")

    def test_puzzle_hides_answers(self):
        demo = Demo(Predictor("A1"))
        for key in live_demo.PUZZLES:
            fields = {"id", "objective", "side", "need", "black", "white"}
            self.assertEqual(set(demo.puzzle(key)), fields)


class ReplayTest(unittest.TestCase):
    def test_games(self):
        games = live_replay.load()["games"]
        self.assertEqual([len(g["turns"]) for g in games], [16, 11])
        self.assertEqual(games[0]["line"], ["D5", "E6", "F7", "G8", "H9", "I10"])
        self.assertEqual(set(games[1]["line"]), {"K4", "K5", "K6", "K7", "K8", "K9"})

    def test_standalone_file_is_current_and_self_contained(self):
        page = live_replay.build()
        self.assertEqual(live_replay.OUTPUT.read_text(), page, "請重新執行 connect6.live_replay")
        for bad in ('src="', 'href="/', "https://"):
            self.assertNotIn(bad, page)


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.predict = Predictor("Q17 Q18", delay=0.4)
        self.demo, self.worker = Demo(self.predict), Worker()
        self.demo.phase = "ready"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), live_demo.BaseHTTPRequestHandler)
        self.port = self.server.server_port
        self.server.RequestHandlerClass = live_demo.make_handler(self.demo, self.worker, self.port)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self.worker.run, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def call(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json"} | (headers or {})
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data, headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def test_same_request_shares_one_generation(self):
        out = []
        body = request(turns("J10"))
        threads = [
            threading.Thread(
                target=lambda i=i: out.append(self.call("/api/play", body | {"request_id": i}))
            )
            for i in range(4)
        ]
        for t in threads:
            t.start()
        time.sleep(0.1)
        code, info = self.call("/api/info")  # 計算時仍能回應狀態
        self.assertEqual((code, json.loads(info)["busy"]), (200, True))
        code, _ = self.call("/api/play", request(turns("K10"), game_id="other"))
        self.assertEqual(code, 409)
        for t in threads:
            t.join()
        self.assertEqual(self.predict.calls, 1)
        self.assertEqual([c for c, _ in out], [200] * 4)
        self.assertEqual({json.loads(b)["request_id"] for _, b in out}, {0, 1, 2, 3})
        self.call("/api/play", body)  # 停止等待後重試，沿用已算完的結果
        self.assertEqual(self.predict.calls, 1)

    def test_writing_goes_only_to_the_request_being_answered(self):
        def slow(prompt, board, need):
            self.worker.write("理由：寫到一半")
            time.sleep(0.4)
            return {"output": "理由：測試。\n落子：Q17 Q18", "changes": [], "forced_line": None}

        def writing(key):
            code, body = self.call("/api/writing", {"request_id": key})
            self.assertEqual(code, 200)
            return json.loads(body)["text"]

        self.demo.predict = slow
        self.worker.write("暖機時沒有題目，不應該出錯")
        self.assertIsNone(writing("r"))
        body = request(turns("J10"))
        t = threading.Thread(target=lambda: self.call("/api/play", body))
        t.start()
        time.sleep(0.15)
        self.assertEqual(writing("r"), "理由：寫到一半")
        self.assertIsNone(writing("other"))
        t.join()
        self.assertIsNone(writing("r"), "算完之後不應該再送出舊的文字")
        self.assertEqual(self.call("/api/writing", {"request_id": ["r"]})[0], 400)

    def test_error_then_retry(self):
        self.predict.moves = ["J10 K10", "Q17 Q18"]  # 第一次回答下在已有棋子的點
        code, body = self.call("/api/play", request(turns("J10")))
        self.assertEqual(code, 500)
        self.assertIn("計算失敗", json.loads(body)["error"])
        self.assertEqual(self.call("/api/play", request(turns("J10")))[0], 200)

    def test_rejects_unknown_paths_and_bad_requests(self):
        for path in ("/live_demo.py", "/../DESIGN.md", "/api/puzzles/t001", "/api/recorded/x"):
            self.assertEqual(self.call(path)[0], 404)
        self.assertEqual(self.call("/api/compare", {"id": "../t304"})[0], 400)
        self.assertEqual(self.call("/api/play", [1])[0], 400)
        self.assertEqual(self.call("/api/play", {}, {"Content-Type": "text/plain"})[0], 400)
        self.assertEqual(self.call("/api/info", headers={"Host": "example.com"})[0], 400)
        self.assertEqual(self.predict.calls, 0)

    def test_not_ready(self):
        self.demo.phase = "loading"
        self.assertEqual(self.call("/api/play", request(turns("J10")))[0], 409)
        self.assertEqual(self.predict.calls, 0)

    def test_second_launch_reuses_running_site(self):
        self.assertEqual(live_demo.running(self.port)["site"], live_demo.SITE)
        run = subprocess.run(
            [sys.executable, "-B", "-m", "connect6.live_demo", "--port", str(self.port)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("已經在執行", run.stdout)
        self.assertNotIn("載入 V5", run.stdout)


if __name__ == "__main__":
    unittest.main()
