"""期末 Demo 新版網站：與 V5 對弈、同題比較兩種決策方式、重播保存的棋譜。

執行（在 Project/ 內；需要約 16 GB 記憶體）：
    .venv-mlx/bin/python -B -m connect6.live_demo --open
然後用瀏覽器開 http://127.0.0.1:8010 。全部在本機執行，不需要網路。
加 --fake 就不載入模型，改由啟發式程式回答，網頁會標示「測試模式」。

V5 的權重只載入一次，兩種模式共用。本程式只讀取模型與評測紀錄，不會寫入任何檔案。
網頁送來每一手的座標，伺服器從頭重播一次並檢查規則，再決定是否請模型下子。
模型只在主執行緒計算，一次一題。網頁請求由其他執行緒處理，計算時仍能回應狀態。
V5 每寫出一段文字，就先放在 Worker 供網頁查詢，讓觀眾看著它作答。落子仍等整段寫完才決定。
"""

import argparse
import json
import os
import queue
import random
import re
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import live_replay, make_v42
from .bots import bot_move
from .demo import winner_of
from .eval_v4 import TOKENS
from .eval_v5 import HYBRID, MODEL, MODES
from .eval_v43 import decision, question
from .initiative import defenses
from .make_v5 import ADAPTER
from .paths import MODEL_4BIT, TEST_SET_V2
from .puzzles import load_puzzles, threat_lines
from .rules import BLACK, COLS, WHITE, Board, check_legal, name, other, parse_move
from .search import min_block

PROJECT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
SITE = "a10-v5-live-demo"
VERSION = 1
PORT = 8010
COORD = re.compile(r"[A-S](1[0-9]|[1-9])")
SIDE = {"black": BLACK, "white": WHITE}
SIDE_NAME = {BLACK: "black", WHITE: "white"}
SIDE_TEXT = {BLACK: "黑棋", WHITE: "白棋"}
# 只提供這幾個檔案，網址不會對應到其他路徑
ASSETS = {
    "/": ("live_demo.html", "text/html; charset=utf-8"),
    "/live_demo.css": ("live_demo.css", "text/css; charset=utf-8"),
    "/live_demo.js": ("live_demo.js", "text/javascript; charset=utf-8"),
}
PUZZLES = {
    "t304": "白棋這一手能不能直接連成六子？",
    "t404": "白棋下哪兩子，黑棋下一手就擋不完？",
}
# 搜尋程式的八種介入原因（代碼來自 eval_v43.decision）
REASONS = {
    "win": "這一手可以直接連成六子獲勝。",
    "block": "完整擋住對手下一手就能獲勝的連線。",
    "force": "製造對手兩子擋不完的威脅，下一手必勝。",
    "prevent": "避免對手下一手製造擋不完的威脅。",
    "develop": "發展我方連線，同時限制對手的棋形。",
    "attack": "製造新的威脅，迫使對手防守（不保證獲勝）。",
    "counter": "擋住對手，同時製造我方的威脅。",
    "chain": "連續製造威脅：對手就算全部擋住，下一手仍能製造擋不完的威脅。",
}


BASE = live_replay.BASE  # 未微調的模型。只播放保存的答案，不在現場計算


class BadRequest(Exception):
    """網頁送來的資料有問題（訊息會顯示在網頁上）。"""


class Busy(Exception):
    """模型正在計算另一個局面。"""


# ───── 規則檢查 ─────


def to_cell(text):
    """座標名稱（例如 K10）轉成 (列索引, 欄索引)。"""
    if not isinstance(text, str) or not COORD.fullmatch(text):
        raise BadRequest(f"座標格式錯誤：{str(text)[:20]}")
    return int(text[1:]) - 1, COLS.index(text[0])


def outcome(board):
    """勝負與連成六子的點。下滿而無人獲勝就是和局。"""
    p, line = winner_of(board)
    if p is None and not board.empties():
        return {"winner": "draw", "line": []}
    return {"winner": SIDE_NAME.get(p), "line": line}


def rebuild(turns):
    """依序重播每一手，檢查輪次、子數、空點與終局後是否還有著手。回傳棋盤與上一手。"""
    if not isinstance(turns, list) or len(turns) > 181:
        raise BadRequest("棋譜格式錯誤")
    board, last, over = Board(), [], False
    for i, turn in enumerate(turns, 1):
        if not isinstance(turn, dict) or not isinstance(turn.get("cells"), list):
            raise BadRequest(f"第 {i} 手的格式錯誤")
        if over:
            raise BadRequest(f"棋局在第 {i - 1} 手已經結束")
        p = board.to_move()
        if turn.get("side") != SIDE_NAME[p]:
            raise BadRequest(f"第 {i} 手應該輪到{SIDE_TEXT[p]}")
        cells = [to_cell(x) for x in turn["cells"]]
        for x in cells:
            if board.get(x):
                raise BadRequest(f"第 {i} 手的 {name(x)} 已經有棋子")
        err = check_legal(board, cells, board.stones_this_turn())
        if err:
            raise BadRequest(f"第 {i} 手不合規則：{err}")
        for x in cells:
            board.put(x, p)
        last = cells
        # 只有剛下的一方可能連成六子
        over = board.has_six(p) or not board.empties()
    return board, last


def read_game(data):
    """檢查對局請求共用的欄位。"""
    if data.get("human") not in SIDE:
        raise BadRequest("human 必須是 black 或 white")
    if data.get("mode") not in MODES:
        raise BadRequest("模式不正確")
    return rebuild(data.get("turns"))


def explain(result, proposal):
    """把一次決策整理成網頁要顯示的欄位。模型提案與實際落子分開，不重組成一句話。"""
    changed = set(result["proposal"]) != set(result["move"])
    code = result["override"] if changed else None
    return {
        "proposal": result["proposal"],
        "move": result["move"],
        "override": code,
        "reason": REASONS[code] if code else None,
        "decode_adjusted": bool(proposal["changes"]),
        "forced_line": proposal["forced_line"] is not None,
        "model_text": proposal["output"],
    }


def distinct_lines(board, p):
    """p 的威脅視窗，只保留空點不同的線。空點相同的視窗，擋法完全一樣。"""
    seen = {}
    for w in board.threats(p):
        gaps = frozenset(x for x in w if not board.get(x))
        seen.setdefault(gaps, w)
    return [
        {"cells": list(map(name, w)), "gaps": sorted(map(name, gaps))} for gaps, w in seen.items()
    ]


def illustrate(item, move):
    """由規則計算圖解：獲勝連線、威脅、最少要幾子才擋得完，以及兩子以內的擋法。"""
    board, p = item["board"].copy(), item["player"]
    for x in move:
        board.put(to_cell(x), p)
    out = outcome(board) | {"threats": [], "lines": 0, "need": 0, "defense": None}
    if out["winner"]:
        return out
    windows = board.threats(p)
    out["threats"] = distinct_lines(board, p)
    out["lines"] = len(threat_lines(board, p))  # 相鄰的視窗在同一條線上，只算一條
    out["need"] = min_block(board, windows)
    if out["need"] not in (1, 2):
        return out
    gaps = [frozenset(x for x in w if not board.get(x)) for w in windows]
    if out["need"] == 1:
        reply = [min(frozenset.intersection(*gaps))]
    else:
        reply = list(defenses(gaps)[0])
    after = board.copy()
    for x in reply:
        after.put(x, other(p))
    if after.threats(p):
        raise RuntimeError("防守示範沒有擋住所有威脅")
    out["defense"] = list(map(name, reply))
    return out


# ───── 對局與解題 ─────


class Demo:
    """網站的全部邏輯。predict 是唯一會呼叫模型的函式，測試時可以換成固定回答。"""

    def __init__(self, predict=None, test=False):
        self.predict, self.test = predict, test
        self.items = {d["id"]: d for d in load_puzzles(TEST_SET_V2) if d["id"] in PUZZLES}
        self.replays = live_replay.load()
        self.phase, self.error, self.loads = "loading", None, 0

    def info(self):
        return {
            "site": SITE,
            "version": VERSION,
            "phase": self.phase,
            "error": self.error,
            "test": self.test,
            "model_loads": self.loads,
            "modes": list(MODES),
            "puzzles": list(PUZZLES),
            "pid": os.getpid(),
        }

    def validate(self, data):
        board, _ = read_game(data)
        return {
            "side": SIDE_NAME[board.to_move()],
            "need": board.stones_this_turn(),
            **outcome(board),
        }

    def play(self, data):
        """輪到 V5 就下一手。已分出勝負或輪到人時，不呼叫模型。"""
        board, last = read_game(data)
        p, need = board.to_move(), board.stones_this_turn()
        out = {
            "game_id": data.get("game_id"),
            "request_id": data.get("request_id"),
            "mode": data["mode"],
            "side": SIDE_NAME[p],
            "move": None,
            **outcome(board),
        }
        if out["winner"] or p == SIDE[data["human"]]:
            return out
        start = time.monotonic()
        proposal = self.predict(make_v42.build_prompt(board, p, need, last or None), board, need)
        generated = time.monotonic()
        result = decision(board, p, proposal, data["mode"])
        done = time.monotonic()
        for x in result["move"]:
            board.put(to_cell(x), p)
        return (
            out
            | explain(result, proposal)
            | outcome(board)
            | {
                "seconds": round(done - start, 2),
                "generate_seconds": round(generated - start, 2),
                "search_seconds": round(done - generated, 2),
            }
        )

    def puzzle(self, key):
        """只給題目，不含保存的答案。"""
        item = self.items[key]
        board = item["board"]
        return {
            "id": key,
            "objective": PUZZLES[key],
            "side": SIDE_NAME[item["player"]],
            "need": 2,
            **{
                side: [name((r, c)) for r in range(19) for c in range(19) if board.get((r, c)) == p]
                for side, p in SIDE.items()
            },
        }

    def compare(self, key, predict=None):
        """生成一次提案，分別用兩種模式決策並評分。"""
        item = self.items[key]
        start = time.monotonic()
        row = question(item, predict or self.predict, MODES)
        total = time.monotonic() - start
        return {
            "id": key,
            "recorded": False,
            "seconds": round(total, 2),
            "generate_seconds": row["seconds"],
            "results": {BASE: self.before(key)}
            | {mode: self.graded(item, row, mode) for mode in MODES},
            "totals": self.replays["totals"],
        }

    def graded(self, item, row, mode):
        return (
            explain(row[mode], row)
            | {"solved": row[mode]["solved"]}
            | {"picture": illustrate(item, row[mode]["move"])}
        )

    def before(self, key):
        """未微調模型保存的答案，用同一套規則重新評分。不呼叫模型，時間是當時的紀錄。"""
        item, saved = self.items[key], self.replays["before"][key]
        row = question(item, lambda prompt, board, need: saved, (BASE,))
        assert row[BASE]["move"] == saved[BASE]["move"]
        return self.graded(item, row, BASE) | {
            "seconds": saved["seconds"],
            "token_limit": live_replay.BASE_TOKENS,
        }

    def recorded(self, key):
        """保存的回答重新評分。不呼叫模型，時間是當時的紀錄。"""
        saved = self.replays["answers"][key]
        out = self.compare(key, lambda prompt, board, need: saved)
        return out | {"recorded": True, "seconds": saved["seconds"], "generate_seconds": None}


def fake_predict(delay=0.0, write=lambda text: None):
    """測試用：不載入模型，由啟發式程式回答。文字也分段送出，方便測試網頁。"""

    def predict(prompt, board, need):
        cells = bot_move(board, board.to_move(), need, random.Random(0))
        text = "理由：測試模式，沒有載入模型。\n落子：" + " ".join(map(name, cells))
        for i in range(1, len(text) + 1):
            time.sleep(delay / len(text))
            write(text[:i])
        return {"output": text, "changes": [], "forced_line": None}

    return predict


# ───── 一次只算一題 ─────


class Worker:
    """模型在主執行緒計算。相同的請求共用同一次計算，不同的請求在忙碌時會被拒絕。"""

    def __init__(self):
        self.jobs = queue.Queue()
        self.lock = threading.Lock()
        self.job = None  # 最近一題，可能還在算，也可能已經算完
        self.current = None  # 主執行緒正在算的那一題

    def busy(self):
        job = self.job
        return bool(job and not job["done"].is_set())

    def write(self, text):
        """模型目前寫到哪裡。暖機時沒有題目，直接略過。"""
        if self.current:
            self.current["text"] = text

    def writing(self, request_id):
        """只回答正在計算的那個請求。別的局面或已經算完的文字不會送到網頁。"""
        job = self.current
        return job["text"] if job and request_id in job["requests"] else None

    def submit(self, key, func, request_id=None):
        """逾時後重試或重新整理網頁時，key 相同就接續同一次計算，不會重算。"""
        with self.lock:
            job = self.job
            if not job or job["key"] != key or job.get("error"):
                if self.busy():
                    raise Busy("V5 還在計算上一個局面")
                job = self.job = {
                    "key": key,
                    "func": func,
                    "done": threading.Event(),
                    "text": "",
                    "requests": set(),
                }
                self.jobs.put(job)
            job["requests"].add(request_id)
        job["done"].wait()
        if job.get("error"):
            raise RuntimeError(job["error"])
        return job["result"]

    def run(self):
        while True:
            job = self.current = self.jobs.get()
            try:
                job["result"] = job["func"]()
            except Exception as e:  # 錯誤交給網頁顯示，伺服器繼續執行
                traceback.print_exc()
                job["error"] = str(e) or repr(e)
            self.current = None
            job["done"].set()


# ───── HTTP ─────


def make_handler(demo, worker, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def ready():
        if demo.phase != "ready":
            raise Busy("V5 還沒準備好")

    def play(data):
        board, _ = read_game(data)  # 先擋掉不合規則的資料，不佔用模型
        if outcome(board)["winner"] or board.to_move() == SIDE[data["human"]]:
            return demo.play(data)
        ready()
        key = json.dumps([data.get("game_id"), data["human"], data["mode"], data["turns"]])
        result = worker.submit(key, lambda: demo.play(data), data.get("request_id"))
        return result | {"request_id": data.get("request_id")}

    def compare(data):
        if data.get("id") not in PUZZLES:
            raise BadRequest("沒有這一題")
        ready()
        key = json.dumps(["compare", data["id"], data.get("request_id")])
        result = worker.submit(key, lambda: demo.compare(data["id"]), data.get("request_id"))
        return result | {"request_id": data.get("request_id")}

    def writing(data):
        if not isinstance(data.get("request_id"), str):
            raise BadRequest("缺少 request_id")
        return {"text": worker.writing(data["request_id"])}

    gets = {
        "/api/info": lambda: demo.info() | {"busy": worker.busy()},
        "/api/replays": lambda: demo.replays["games"],
    }
    for key in PUZZLES:
        gets[f"/api/puzzles/{key}"] = lambda key=key: demo.puzzle(key)
        gets[f"/api/recorded/{key}"] = lambda key=key: demo.recorded(key)
    posts = {
        "/api/validate": demo.validate,
        "/api/play": play,
        "/api/compare": compare,
        "/api/writing": writing,
    }

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # 網頁已經停止等待

        def handle_api(self, func, *args):
            try:
                if self.headers.get("Host") not in hosts:
                    raise BadRequest("只接受本機網址")
                self.send(200, func(*args))
            except (BadRequest, json.JSONDecodeError, UnicodeDecodeError) as e:
                self.send(400, {"error": str(e)})
            except Busy as e:
                self.send(409, {"error": str(e)})
            except Exception as e:
                self.send(500, {"error": f"計算失敗：{e}"})

        def do_GET(self):
            if self.path in ASSETS:
                file, kind = ASSETS[self.path]
                self.send(200, (HERE / file).read_bytes(), kind)
            elif self.path in gets:
                self.handle_api(gets[self.path])
            else:
                self.send(404, {"error": "找不到這個網址"})

        def do_POST(self):
            if self.path not in posts:
                return self.send(404, {"error": "找不到這個網址"})
            self.handle_api(lambda: posts[self.path](self.read_json()))

        def read_json(self):
            size = int(self.headers.get("Content-Length") or 0)
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 100_000:
                raise BadRequest("資料格式錯誤")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise BadRequest("資料格式錯誤")
            return data

        def log_message(self, *args):  # 不印每一個請求
            pass

    return Handler


# ───── 啟動 ─────


def running(port):
    """這個連接埠上是不是已經有本網站。回傳它的狀態，沒有就回傳 None。"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=2) as r:
            info = json.load(r)
        return info if info.get("site") == SITE else None
    except (OSError, ValueError, AttributeError):
        return None


def streaming(model, tok, limit, write):
    """和 constrained.decoder 相同的解碼，只多了每寫出一段就呼叫 write。

    mlx_lm.generate 本身就是把 stream_generate 的片段接起來，所以回答不會改變。
    """
    from mlx_lm import stream_generate

    from .constrained import Coordinates, LegalSampler

    vocab = Coordinates(tok)

    def predict(prompt, board, need):
        sampler, text = LegalSampler(vocab, board, need, limit), ""
        write(text)
        for part in stream_generate(model, tok, prompt, max_tokens=limit, sampler=sampler):
            text += part.text
            write(text)
        err = check_legal(board, parse_move(text), need)
        if err or not sampler.done:
            raise ValueError(f"限制解碼失敗：{err}，回答：{text}")
        return {"output": text, "changes": sampler.changes, "forced_line": sampler.append_line}

    return predict


def load_v5(write=lambda text: None):
    """載入基礎模型與 V5 權重，各讀一次。只讀取本機檔案。"""
    for path in (Path(MODEL_4BIT), ADAPTER / "adapters.safetensors"):
        if not path.exists():
            raise FileNotFoundError(f"找不到檔案：{path}")
    from mlx_lm import load

    model, tok = load(MODEL_4BIT, adapter_path=str(ADAPTER))
    return streaming(model, tok, TOKENS, write)


def warm_up(demo):
    """先算一次空棋盤（1 子）和一次一般回合（2 子），確認兩種模式都能合法落子。"""
    for human, mode, turns in (
        ("white", MODEL, []),
        ("black", HYBRID, [{"side": "black", "cells": ["J10"]}]),
    ):
        result = demo.play({"human": human, "mode": mode, "turns": turns})
        rebuild([*turns, {"side": result["side"], "cells": result["move"]}])
        print(f"暖機 {mode}：{' '.join(result['move'])}（{result['seconds']} 秒）", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--open", action="store_true", help="準備好之後自動開啟瀏覽器")
    ap.add_argument("--fake", action="store_true", help="不載入模型（只用來測試網頁）")
    ap.add_argument("--fake-delay", type=float, default=1.0, help="測試模式每一手等待的秒數")
    a = ap.parse_args()
    os.chdir(PROJECT)
    os.environ["HF_HUB_OFFLINE"] = "1"  # 不允許自動下載
    url = f"http://127.0.0.1:{a.port}"

    info = running(a.port)
    if info:
        kind = "測試模式" if info["test"] else "V5"
        print(f"網站已經在執行（{kind}，狀態：{info['phase']}），直接使用：{url}")
        if a.open:
            webbrowser.open(url)
        return
    demo, worker = Demo(test=a.fake), Worker()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(demo, worker, a.port))
    except OSError as e:
        sys.exit(f"連接埠 {a.port} 被其他程式使用（{e}）。請改用 --port，或開啟 A10_Replay.html。")
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    start = time.monotonic()
    try:
        print("測試模式：不載入模型。" if a.fake else "載入 V5 中……", flush=True)
        demo.predict = fake_predict(a.fake_delay, worker.write) if a.fake else load_v5(worker.write)
        demo.loads += not a.fake
        demo.phase = "warming"
        if not a.fake:
            warm_up(demo)
        demo.phase = "ready"
    except Exception as e:
        traceback.print_exc()
        sys.exit(f"啟動失敗：{e}\n現場可以改開 A10_Replay.html（保存的棋譜，不需要模型）。")
    print(f"準備完成（{time.monotonic() - start:.1f} 秒）：{url}（Ctrl+C 結束）", flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        worker.run()
    except KeyboardInterrupt:
        print("已結束")


if __name__ == "__main__":
    main()
