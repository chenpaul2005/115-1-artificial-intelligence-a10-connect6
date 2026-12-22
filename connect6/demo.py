"""期末 Demo：網頁棋盤，人與微調後的語言模型下六子棋。

執行（在 Project/ 內；需要約 16 GB 記憶體）：
    python -m connect6.demo --adapter-path models/adapters/list_v2scan_10000
指定 dir_v4scan_2000、dir_v41scan_2000 或 dir_v42scan_2000 時，會自動套用該版本的棋盤格式。
也可以直接使用 --v43 A（限制合法落點）或 --v43 B（再加攻防檢查），兩者皆載入 V4.2。
使用 --v44 可用同一份權重開啟下一手攻防預判，程式介入時會顯示模型原提案。
使用 --v45 另比較連線發展、反擊與連續威脅。
使用 --v5 model 由微調後的模型在合法座標中選點；--v5 assisted 加上 V4.5 的攻防搜尋。
然後用瀏覽器開 http://127.0.0.1:8000 。全部在本機執行，不需要網路。
加 --fake 就不載入模型，改由啟發式程式回答（只用來測試網頁）。

伺服器不記錄棋局：網頁每次把整個棋盤送過來，伺服器檢查局面、判斷勝負，
輪到模型時請模型下一手再回傳。模型的回答違規時，保留合法的子，缺的子由
啟發式程式補下，並在回傳的資料中標示（和 play_llm.py 的寬鬆規則相同）。
"""

import argparse
import json
import os
import random
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from .bots import bot_move
from .paths import MODEL_4BIT
from .play_llm import make_llm_player, prompt_for_adapter
from .rules import BLACK, COLS, WHITE, WINDOWS, Board, check_legal, name

PAGE = os.path.join(os.path.dirname(__file__), "demo.html")
COORD = re.compile(r"^[A-S](1[0-9]|[1-9])$")
SIDE = {"black": BLACK, "white": WHITE}
SIDE_NAME = {BLACK: "black", WHITE: "white"}


class BadRequest(Exception):
    """網頁送來的資料有問題（訊息會顯示在網頁上）。"""


def to_cell(text):
    """座標名稱（例如 K10）轉成 (列索引, 欄索引)。"""
    if not isinstance(text, str) or not COORD.match(text):
        raise BadRequest(f"座標格式錯誤：{text!r}")
    return int(text[1:]) - 1, COLS.index(text[0])


def read_board(data):
    """從網頁送來的資料建立棋盤，並檢查雙方的子數是否合理。"""
    board = Board()
    for side, p in SIDE.items():
        for text in data.get(side, []):
            cell = to_cell(text)
            if board.get(cell) != 0:
                raise BadRequest(f"{text} 重複出現")
            board.put(cell, p)
    b, w = board.count(BLACK), board.count(WHITE)
    if not ((b == 0 and w == 0) or b - w in (1, -1)):
        raise BadRequest(f"子數不合理（黑 {b}、白 {w}）")
    return board


def winner_of(board):
    """已經連成六子的一方與那條線上的點；還沒分出勝負回傳 (None, [])。"""
    for p in (BLACK, WHITE):
        line = {x for w in WINDOWS if all(board.get(y) == p for y in w) for x in w}
        if line:
            return p, sorted(name(x) for x in line)
    return None, []


def fake_player(log):
    """測試用：不載入模型，由啟發式程式下，回答文字標明是測試模式。"""

    def player(board, p, need, last, rng):
        cells = bot_move(board, p, need, rng)
        names = [name(x) for x in cells]
        text = (
            "我方的威脅：無\n對手的威脅：無\n"
            "理由：（測試模式：沒有載入模型，這一手由啟發式程式下。）\n"
            f"落子：{' '.join(names)}"
        )
        log.append({"move": names, "illegal": None, "played": names, "output": text})
        return cells

    return player


class Game:
    """Demo 的全部邏輯；和 HTTP 分開，方便直接測試。"""

    def __init__(self, player, log, label):
        self.player, self.log, self.label = player, log, label
        self.rng = random.Random()

    def state(self, board):
        p, line = winner_of(board)
        if p is None and len(board.empties()) < 2:
            return {"winner": "draw", "line": []}
        return {"winner": SIDE_NAME.get(p), "line": line}

    def play(self, data):
        """輪到模型就下一手；回傳這一手的說明與目前的勝負。"""
        if data.get("human") not in SIDE:
            raise BadRequest("human 必須是 black 或 white")
        board = read_board(data)
        out = {"move": None, **self.state(board)}
        p = board.to_move()
        if out["winner"] or p == SIDE[data["human"]]:
            return out  # 已分出勝負，或還輪不到模型
        need = board.stones_this_turn()
        last = [to_cell(x) for x in data.get("last") or []] or None
        del self.log[:]
        t = time.time()
        cells = self.player(board, p, need, last, self.rng)
        info = self.log[-1]
        if check_legal(board, cells, need) is not None:  # 補下之後不應該再違規
            raise RuntimeError(f"著手仍然違規：{info}")
        output = info["output"]
        if info.get("changes"):
            output = "解碼：已限制為合法落點，原說明中的座標可能不符。\n落子：" + " ".join(
                info["proposal"]
            )
        if info.get("override"):
            action = {
                "win": "直接獲勝",
                "block": "擋住所有威脅",
                "force": "製造對手兩子擋不完的威脅",
                "prevent": "避免對手下一手製造擋不完的威脅",
                "develop": "兼顧連線發展與限制對方棋形",
                "counter": "擋住對手並同時製造威脅",
                "attack": "主動製造威脅，迫使對手防守",
                "chain": "對手即使全擋，下一手仍能製造擋不完的威脅",
            }[info["override"]]
            output = (
                f"模型提議：{' '.join(info['proposal'])}\n程式改下：{action}\n"
                f"落子：{' '.join(info['move'])}"
            )
        for x in cells:
            board.put(x, p)
        return {
            "move": [name(x) for x in cells],
            "side": SIDE_NAME[p],
            "answer": info.get("proposal", info["move"]),
            "illegal": info.get("illegal"),
            "output": output,
            "seconds": round(time.time() - t, 1),
            **self.state(board),
        }

    def bot(self, data):
        """「程式代下」：由啟發式程式替輪到的一方下一手。"""
        board = read_board(data)
        if self.state(board)["winner"]:
            raise BadRequest("棋局已經結束")
        p = board.to_move()
        cells = bot_move(board, p, board.stones_this_turn(), self.rng)
        return {"move": [name(x) for x in cells], "side": SIDE_NAME[p]}


def make_handler(game):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:  # 每次重新讀檔，修改網頁後不必重開伺服器
                    self.send(200, f.read(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self.send(200, {"label": game.label})
            else:
                self.send(404, {"error": "找不到這個網址"})

        def do_POST(self):
            action = {"/api/play": game.play, "/api/bot": game.bot}.get(self.path)
            if action is None:
                return self.send(404, {"error": "找不到這個網址"})
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if size > 100_000:
                    raise BadRequest("資料太大")
                data = json.loads(self.rfile.read(size) or b"{}")
                if not isinstance(data, dict):
                    raise BadRequest("資料格式錯誤")
                self.send(200, action(data))
            except (BadRequest, json.JSONDecodeError) as e:
                self.send(400, {"error": str(e)})
            except Exception as e:  # 任何錯誤都回給網頁顯示，伺服器繼續執行
                print("error:", repr(e), flush=True)
                self.send(500, {"error": f"伺服器發生錯誤：{e}"})

        def log_message(self, *args):  # 不印每一個請求
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_4BIT)
    ap.add_argument("--adapter-path", help="微調後的 adapter 資料夾；不給就是未微調的模型")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--v43", choices=("A", "B"), help="使用 V4.2 權重搭配指定解碼模式")
    modes.add_argument("--v44", action="store_true", help="V4.2 權重加上下一手攻防預判")
    modes.add_argument("--v45", action="store_true", help="V4.2 權重加上反擊與連續威脅搜尋")
    modes.add_argument(
        "--v5", choices=("model", "assisted"), help="V5 自行選點或加上 V4.5 攻防搜尋"
    )
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fake", action="store_true", help="不載入模型，由啟發式程式回答（測試用）")
    a = ap.parse_args()
    mode = "V4.5" if a.v45 else "V4.4" if a.v44 else a.v43
    if a.v5:
        mode = "V5" if a.v5 == "model" else "V5-assisted"
    if mode:
        from .eval_v43 import ADAPTER, decoder, make_player

        if a.fake or a.adapter_path or a.model != MODEL_4BIT:
            ap.error("此模式會自動選擇基礎模型及微調權重，不能同時指定其他模型或測試模式")
        a.adapter_path = str(ADAPTER)
        if a.v5:
            from .make_v5 import ADAPTER as V5_ADAPTER

            a.adapter_path = str(V5_ADAPTER)

    log = []
    if a.fake:
        player, label = fake_player(log), "測試模式（啟發式程式，沒有載入模型）"
    else:
        from mlx_lm import load

        print("載入模型中……", flush=True)
        model, tok = load(a.model, adapter_path=a.adapter_path)
        if mode:
            player = make_player(decoder(model, tok, a.max_tokens), mode, log)
        else:
            player = make_llm_player(
                model, tok, log, a.max_tokens, prompt_fn=prompt_for_adapter(a.adapter_path)
            )
        base = os.path.basename(a.model.rstrip("/"))
        label = (
            f"{base}＋{os.path.basename(a.adapter_path.rstrip('/'))}" if a.adapter_path else base
        )
        if a.v43:
            label += " · V4.3A 合法落點" if a.v43 == "A" else " · V4.3B 合法落點＋程式攻防檢查"
        if a.v44:
            label += " · V4.4 合法落點＋程式攻防預判"
        if a.v45:
            label += " · V4.5 合法落點＋程式反擊與連續威脅搜尋"
        if a.v5:
            label += " · V5 合法落點" if a.v5 == "model" else " · V5 合法落點＋V4.5 攻防搜尋"
    # 單一執行緒：一次只處理一個請求，模型永遠在主執行緒上執行
    server = HTTPServer(("127.0.0.1", a.port), make_handler(Game(player, log, label)))
    print(f"Demo 已啟動：http://127.0.0.1:{a.port}（Ctrl+C 結束）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("已結束")


if __name__ == "__main__":
    main()
