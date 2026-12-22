"""一般能力題組：檢查微調之後，模型原本的能力有沒有變差。

題組是 50 題固定的中文問答（data/general/general_v1.jsonl），分成常識、數學、
邏輯推理、語文、程式與 AI 五類各 10 題，和六子棋無關。同一份題目分別問
未微調的模型與加上 adapter 的模型，比較答對題數。

評分方式（固定，由程式自動評分）：
- 提示詞要求模型在最後一行寫「答案：…」。有這一行就只看這一行，沒有就看整個回答。
- 每一題有一組可接受的答案，回答裡出現其中任何一個就算對。
- 比對前先去掉空白、反斜線並轉成小寫；答案是數字時，必須是完整的數字
  （答案 12 不會被 120 或 3.12 誤判成對）。
這種評分很寬鬆：只確認關鍵詞有出現，不判斷整句話是否正確。

執行（在 Project/ 內；需要約 16 GB 記憶體）：
    python -m connect6.eval_general --out results/general/base.jsonl
    python -m connect6.eval_general --adapter-path <adapter> --out results/general/<名稱>.jsonl
"""

import argparse
import json
import os
import re
import time

from .paths import GENERAL_SET, MODEL_4BIT

SYSTEM = "你是一個樂於助人的助理。請用繁體中文簡短回答，並在最後一行用這個格式寫出答案：答案：…"


def build_prompt(question):
    """和六子棋的提示詞一樣，直接組成 Qwen 的聊天格式，並關閉思考模式。"""
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def normalize(text):
    """去掉空白與反斜線、轉成小寫，並去掉數字裡的千分位逗號（5,050 → 5050）。"""
    text = re.sub(r"[\s\\]", "", text).lower()
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def is_correct(reply, answers):
    """回答裡是否出現任何一個可接受的答案。"""
    lines = [ln for ln in reply.splitlines() if "答案" in ln]
    text = normalize(lines[-1].split("答案", 1)[1] if lines else reply)
    for ans in answers:
        ans = normalize(ans)
        if re.fullmatch(r"[0-9.]+", ans):
            # 數字：前後不能再接數字或小數點
            if re.search(rf"(?<![0-9.]){re.escape(ans)}(?![0-9]|\.[0-9])", text):
                return True
        elif ans in text:
            return True
    return False


def load_questions(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def summarize(rows):
    """各類別與全部的答對題數。"""
    cats = list(dict.fromkeys(r["category"] for r in rows))
    parts = []
    for cat in cats:
        part = [r for r in rows if r["category"] == cat]
        parts.append(f"{cat} {sum(r['correct'] for r in part)}/{len(part)}")
    total = sum(r["correct"] for r in rows)
    return f"{'  '.join(parts)}  total {total}/{len(rows)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_4BIT)
    ap.add_argument("--adapter-path", help="微調後的 adapter 資料夾；不給就評估未微調的模型")
    ap.add_argument("--questions", default=GENERAL_SET)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--out", required=True, help="每題結果的輸出檔（.jsonl）")
    a = ap.parse_args()

    # 需要時才匯入 MLX，評分函式才能在沒有 MLX 的電腦上使用
    import mlx.core as mx
    from mlx_lm import generate, load

    print("settings:", json.dumps(vars(a), ensure_ascii=False), flush=True)
    model, tok = load(a.model, adapter_path=a.adapter_path)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rows = []
    t0 = time.time()
    with open(a.out, "w") as f:
        for q in load_questions(a.questions):
            t = time.time()
            reply = generate(model, tok, build_prompt(q["question"]), max_tokens=a.max_tokens)
            row = {
                "id": q["id"],
                "category": q["category"],
                "correct": is_correct(reply, q["answers"]),
                "has_answer_line": any("答案" in ln for ln in reply.splitlines()),
                "seconds": round(time.time() - t, 1),
                "output": reply,
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            last = reply.strip().splitlines()[-1] if reply.strip() else ""
            print(f"{row['id']} {'O' if row['correct'] else 'X'} {row['seconds']} s  {last[:60]}")

    print(summarize(rows))
    print(f"total {time.time() - t0:.0f} s, peak memory {mx.get_peak_memory() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
