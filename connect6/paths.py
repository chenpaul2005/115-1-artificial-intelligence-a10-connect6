"""專題共用的檔案路徑（相對路徑以 Project/ 為基準）。"""

import os

# 基礎模型：Qwen3.8-27B 的 MLX 4-bit 版本（由 LM Studio 下載）
MODEL_4BIT = os.path.expanduser("~/.lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-4bit")

# 六子棋資料夾與固定測試題組
DATA_DIR = "data/connect6"
TEST_SET = f"{DATA_DIR}/test_v1.jsonl"  # 200 題：win、block
TEST_SET_V2 = f"{DATA_DIR}/test_v2.jsonl"  # 300 題：block2、race、force
TEST_SETS = (TEST_SET, TEST_SET_V2)
# 開發題組：調整資料或回答格式時用它比較，測試題組只用來報告最後的成績
DEV_SET = f"{DATA_DIR}/dev_v2.jsonl"

# 一般能力題組（中文問答），用來檢查微調有沒有損害原本的能力
GENERAL_SET = "data/general/general_v1.jsonl"
