"""V4 系列限時執行。建立 adapter 目錄下的 PAUSE 檔會終止目前的子程序並停止後續工作。"""

import argparse
import fcntl
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import directional, make_v42, occupancy
from .directional import ADAPTER, RESULTS

PAUSE = ADAPTER / "PAUSE"


def available() -> float:
    """依 macOS 的分頁大小，扣掉匿名、固定及壓縮記憶體。"""
    info = subprocess.check_output(["vm_stat"], text=True)
    pages = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", info, re.M)}
    size = int(re.search(r"page size of (\d+)", info)[1])
    total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    used = (
        pages["Anonymous pages"]
        - pages["Pages purgeable"]
        + pages["Pages wired down"]
        + pages["Pages occupied by compressor"]
    )
    return (total - used * size) / 2**30


def log(message: str) -> None:
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


def stopping(end: float, pause: Path = PAUSE) -> bool:
    if time.time() >= end:
        pause.touch()
    return pause.exists()


def watch(command: list[str], output: Path, end: float, pause: Path = PAUSE) -> int:
    """只控制這一次啟動的子程序，不影響其他專案。"""
    if stopping(end, pause):
        return 75
    with output.open("a") as f:
        job = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        log(f"pid={job.pid} → {output}")
        while job.poll() is None:
            if stopping(end, pause):
                job.terminate()
                try:
                    job.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    job.kill()
                    job.wait()
                log(f"已停止 pid={job.pid}")
                return 75
            time.sleep(1)
        return job.returncode


def run(stage: str, command: list[str], minimum: int, end: float, adapter: Path = ADAPTER) -> None:
    pause = adapter / "PAUSE"
    output = RESULTS / f"{stage}_{adapter.name}.log"
    for attempt in range(1, 11):
        consecutive = 0
        while consecutive < 3:
            if stopping(end, pause):
                raise SystemExit(75)
            if consecutive:
                time.sleep(5)
            free = available()
            consecutive = consecutive + 1 if free >= minimum else 0
            if not consecutive:
                time.sleep(10)
        log(f"{stage} 第 {attempt} 次，空閒 {free:.1f} GiB")
        code = watch([sys.executable, "-u", "-m", *command], output, end, pause)
        if stopping(end, pause):
            log("已暫停，保留存檔。")
            raise SystemExit(75)
        if code == 0:
            log(f"{stage} 完成")
            return
        log(f"{stage} 結束碼 {code}，稍後重試")
        time.sleep(30)
    raise SystemExit(f"{stage} 已重試十次，請檢查紀錄")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", required=True, help="含時區的 ISO 日期與時間")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--v41", action="store_true", help="使用 V4.1 的資料、權重與暫停檔")
    mode.add_argument("--v42", action="store_true", help="從 V4 權重副本訓練 V4.2")
    mode.add_argument("--control", action="store_true", help="只執行 V2 同提示詞的對照評測")
    mode.add_argument("--previous", action="store_true", help="只測試標示我方上一手的嚴格對局")
    a = ap.parse_args()
    end = datetime.fromisoformat(a.until).timestamp()
    version = make_v42 if a.v42 else occupancy if a.v41 else directional
    adapter = version.ADAPTER
    pause = adapter / "PAUSE"
    adapter.mkdir(exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    with (adapter / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stopping(end, pause):
            raise SystemExit("已暫停")
        if a.previous:
            run("previous", ["connect6.previous_v4"], 26, end)
            return
        if a.control:
            run("control", ["connect6.control_v4"], 26, end)
            return
        if not (adapter / "adapters.safetensors").exists():
            extra = []
            if a.v42:
                extra = ["--init-adapter", str(adapter / "start_v4"), "--lr", "3e-5"]
            run(
                "train",
                [
                    "connect6.train_lora",
                    "--data",
                    str(version.DATA),
                    "--adapter-path",
                    str(adapter),
                    "--iters",
                    "2000",
                    "--report",
                    "10",
                    "--eval-every",
                    "500",
                    "--resume",
                    *extra,
                ],
                60,
                end,
                adapter,
            )
        args = ["--v42"] if a.v42 else ["--v41"] if a.v41 else []
        run("eval", ["connect6.eval_v4", *args], 26, end, adapter)


if __name__ == "__main__":
    main()
