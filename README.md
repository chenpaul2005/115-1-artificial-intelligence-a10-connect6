# 在本機微調大型語言模型：以六子棋驗證微調成效

人工智慧導論 · A10 組 · 期末專題

我們在一台 Mac 上微調 270 億參數的開源語言模型 Qwen3.8-27B，教它下六子棋（Connect6），再用固定題目與完整對局量測它學到多少。棋盤規則明確，每一手都能由程式判定對錯，因此適合用來檢驗微調成效。

![展示網站：V5 說明自己為什麼這樣下](demo_screenshots/03_v5_explains.png)

## 先看結果

**資料越多，解題越好。** 同一個基礎模型、同一套提示詞、同一批 500 題，沒有任何程式協助：

| 訓練資料 | 400 筆 | 2,000 筆 | 10,000 筆 |
| :--- | ---: | ---: | ---: |
| 答對題數（共 500 題） | 102 | 203 | 285 |

**棋盤的寫法很重要。** 同樣 2,000 筆局面與答案，只在提示詞加上「哪些棋子在同一條線上」，答對題數就從 214 增為 362。

**最終模型 V5 有兩種下法。** 兩種都由程式確保落點合法，差別在有沒有「軍師」。軍師是我們寫的搜尋程式，不是 AI。它會檢查 V5 想下的位置，必要時改下別處。

| 下法 | 固定題 | 對隨機程式 | 對規則程式 | 對搜尋程式 |
| :--- | ---: | ---: | ---: | ---: |
| V5 單獨上場 | 382/500 | 40/40 勝 | 1/40 勝 | 0/40 勝 |
| V5 ＋ 軍師 | 500/500 | 40/40 勝 | 40/40 勝 | 36/40 勝 |

「V5 ＋ 軍師」是混合系統的成績，不能當成模型自己的棋力。

**V5 的提案更常被採用。** 把相同的 709 個局面交給前一版（V4.2）與 V5，軍師直接採用模型提案的次數從 75 次增為 142 次。

### 限制

- 每種設定只訓練一次，沒有估計不同亂數種子造成的差異。資料量增加時，訓練步數也跟著增加。
- V5 並非每項都進步。單獨作答時，它比前一版少答對 13 題（395 → 382），「製造必勝手」從 68 題降為 40 題。
- 未微調的模型在同一批題目只答對 20 題，但有 474 題違規或沒有作答，多數是寫到字數上限還沒寫出落點。這個數字不適合直接當成微調前後的差距。
- 對手都是程式，沒有真人對局的統計。

完整的方法、各版本數據、失敗的嘗試與棋例，見[實驗全紀錄](A10_Connect6_Experiment_Record.md)。

## 不用安裝就能看

下載 [`A10_Replay.html`](A10_Replay.html)，用瀏覽器開啟，就能看兩盤保存的棋局，以及 V5 每一手的想法。不需要網路或模型。

## 和 V5 下棋

需要 Apple Silicon Mac、Python 3.12、[uv](https://docs.astral.sh/uv/)，以及約 17 GB 的磁碟空間。模型執行時約使用 16 GB 記憶體。我們只在 M4 Max（128 GB）上測試過。

1. 建立環境：

   ```bash
   uv venv -p 3.12 .venv-mlx
   uv pip install --python .venv-mlx/bin/python -r requirements-mlx.txt
   ```

2. 下載基礎模型（16.1 GB）：

   ```bash
   .venv-mlx/bin/hf download lmstudio-community/Qwen3.8-27B-MLX-4bit \
     --local-dir ~/.lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-4bit
   ```

3. 取得 V5 權重 `adapters.safetensors`（117 MB），放到 `models/adapters/dir_v5scan_2000/`。GitHub 不接受超過 100 MiB 的檔案，所以權重放在本專案的 Releases 頁面。SHA-256 應為：

   ```text
   b2405d883af5eb4a00352c1c0a1b52c6e96586d7ebf3bf9a13e1372e4380b461
   ```

4. 在 Finder 按兩下 `A10_Start_Demo.command`，或執行：

   ```bash
   .venv-mlx/bin/python -B -m connect6.live_demo --open
   ```

瀏覽器會開啟 `http://127.0.0.1:8010`。所有運算都在本機進行。

只想看網頁介面時，做完第 1 步即可加上 `--fake` 執行。此時由測試程式代替 V5 回答。

## 重新核對成績

這些指令只讀取保存的回答與棋譜，不需要模型：

```bash
python3.12 -m unittest tests.test_live_demo   # 展示網站的測試
python3.12 -m connect6.compare_v5             # 重播棋局，重算 V5 的成績
```

`compare_v5` 會重寫 `results/connect6/v5/` 裡的統計檔，內容應與原檔相同。

## 資料夾

| 位置 | 內容 |
| :--- | :--- |
| `connect6/` | 棋盤規則、出題、資料產生、訓練、評測、搜尋程式與展示網站 |
| `data/connect6/` | 各版訓練資料、固定題（`test_v1`、`test_v2`）與開發題 |
| `data/general/` | 50 題一般中文問答，用來檢查微調的副作用 |
| `results/` | 每一題的原始回答、每一盤的棋譜與訓練紀錄 |
| `models/adapters/` | 各版 LoRA 設定（權重檔不在這裡） |
| `connect6_pilot/` | 最早的可行性試驗 |
| `demo_screenshots/` | 展示網站截圖 |
| `tests/` | 展示網站的自動測試 |

常用的起點：訓練程式是 `connect6/train_lora.py`，V5 的資料產生程式是 `connect6/make_v5.py`，評測程式是 `connect6/eval_v5.py`。

## 模型、資料與工具

- **基礎模型**：[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 的 [MLX 4-bit 版本](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-4bit)，授權為 Apache-2.0。
- **訓練資料**：全部由本專案的程式產生，沒有使用外部棋譜。V5 使用 209 盤勝局中的 1,400 手，加上 600 題戰術題。
- **AI 工具**：開發期間使用 Claude 與 OpenAI Codex 協助寫程式、執行實驗、核對結果與整理紀錄。
- **公開版的調整**：執行紀錄裡的個人電腦路徑已改成 `~` 或相對路徑。`results/` 中的 `.sha256` 是實驗當時的檔案校驗值，因此改過路徑的紀錄檔不會與它相符。題目、模型回答、棋譜與成績都沒有更動。
