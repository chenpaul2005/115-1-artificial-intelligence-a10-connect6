"""啟動 V4.3、V4.4 或 V4.5。各自在 results/connect6/ 的版本目錄使用 PAUSE 檔。"""

import argparse
import fcntl
import os
import sys
import time

from .eval_v43 import OUT
from .run_v4 import available, log, watch


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--v44", action="store_true", help="評測 V4.4 的攻防預判")
    modes.add_argument("--v45", action="store_true", help="評測 V4.5 的連續威脅")
    args = parser.parse_args()
    version = "v45" if args.v45 else "v44" if args.v44 else "v43"
    folder = OUT.with_name(version)
    module = f"connect6.eval_{version}"
    folder.mkdir(exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    pause = folder / "PAUSE"
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if pause.exists():
            raise SystemExit(75)
        while available() < 26:
            if pause.exists():
                raise SystemExit(75)
            time.sleep(2)
        log(f"{module} 開始，可用記憶體 {available():.1f} GiB")
        command = [sys.executable, "-B", "-u", "-m", module]
        code = watch(command, folder / "eval.log", float("inf"), pause)
        log("已暫停" if pause.exists() else f"評測結束，結束碼 {code}")
        raise SystemExit(code)


if __name__ == "__main__":
    main()
