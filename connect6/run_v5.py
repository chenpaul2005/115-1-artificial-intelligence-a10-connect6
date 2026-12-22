"""V5：依序產生勝局、檢查資料、訓練與評測。以 results/connect6/v5/PAUSE 暫停。"""

import argparse
import fcntl
import os
import sys
import time

from .make_v5 import ADAPTER, DATA, OUT, PAUSE
from .run_v4 import available, log, watch


def stage(label: str, module: str, *args: str, minimum: int = 0) -> None:
    if PAUSE.exists():
        raise SystemExit(75)
    while available() < minimum:
        if PAUSE.exists():
            raise SystemExit(75)
        time.sleep(3)
    log(f"{label} 開始，可用記憶體 {available():.1f} GiB")
    cmd = [sys.executable, "-B", "-u", "-m", f"connect6.{module}", *args]
    code = watch(cmd, OUT / f"{label}.log", float("inf"), PAUSE)
    if code or PAUSE.exists():
        log("已暫停" if PAUSE.exists() else f"{label} 結束碼 {code}")
        raise SystemExit(75 if PAUSE.exists() else code)
    log(f"{label} 完成")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-only", action="store_true", help="只產生與檢查訓練資料")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if PAUSE.exists():
            raise SystemExit(75)
        if not DATA.exists():
            stage("teacher", "make_v5", minimum=26)
        for check in ("check_data", "check_overlap"):
            stage(check, check, "--data", str(DATA))
        if args.data_only:
            return
        if not (ADAPTER / "adapters.safetensors").exists():
            stage(
                "train",
                "train_lora",
                "--init-adapter",
                str(ADAPTER / "start_v42"),
                "--data",
                str(DATA),
                "--adapter-path",
                str(ADAPTER),
                "--lr",
                "3e-5",
                "--iters",
                "2000",
                "--resume",
                "--report",
                "10",
                "--eval-every",
                "500",
                minimum=60,
            )
        stage("eval", "eval_v5", minimum=26)
        stage("compare", "compare_v5")


if __name__ == "__main__":
    main()
