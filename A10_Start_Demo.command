#!/bin/bash
# 在 Finder 按兩下就能啟動 V5 展示網站。關閉這個視窗或按 Ctrl+C 就會結束。
cd "$(dirname "$0")" || exit 1
printf '\033]0;V5 展示網站\007'
if [ ! -x .venv-mlx/bin/python ]; then
  echo "找不到執行環境：$PWD/.venv-mlx。現場請改開 A10_Replay.html。"
  read -r -p "按 Enter 關閉"
  exit 1
fi
echo "啟動 V5 展示網站（約 10 秒）。準備好之後會自動開啟瀏覽器。"
# caffeinate 讓電腦在展示期間不會休眠或關閉螢幕
caffeinate -di .venv-mlx/bin/python -B -u -m connect6.live_demo --open "$@"
code=$?
if [ $code -ne 0 ]; then
  echo "網站沒有正常執行（代碼 $code）。備援檔：$PWD/A10_Replay.html"
  read -r -p "按 Enter 關閉"
fi
exit $code
