#!/bin/sh
# 長時間訓練用：等記憶體空出來才開始，當掉就從存檔續訓，訓練完依序評分。
# 在 Project/ 內執行：caffeinate -i sh train_guarded.sh list_v2scan_2000 2000
# $1 = 名稱（資料在 data/connect6/sft_<名稱>，adapter 存到 models/adapters/<名稱>）
# $2 = 訓練步數
# $3 = 每幾步算一次驗證 loss（預設 500）
#
# 暫停：touch models/adapters/<名稱>/PAUSE && pkill -f 'connect6[.]train_lora'
#       （訓練立刻結束並釋放記憶體；最多損失最近 50 步，續訓後的結果與不中斷相同）
# 繼續：rm models/adapters/<名稱>/PAUSE
N=$1
ITERS=$2
EVAL=${3:-500}
[ -n "$N" ] && [ -n "$ITERS" ] || { echo "用法：sh train_guarded.sh <名稱> <步數> [驗證間隔]"; exit 2; }
A=models/adapters/$N
R=results/connect6
PY=".venv-mlx/bin/python -u -m"

avail() {  # 空閒記憶體（GB），算法和手動檢查相同
  vm_stat | awk '/Anonymous pages/{a=$3} /Pages purgeable/{p=$3} /Pages wired down/{w=$4} /occupied by compressor/{c=$5} END{printf "%d", 128-(a-p+w+c)*16384/2^30}'
}
wait_free() {  # 連續 3 次檢查都有 $1 GB 以上才繼續
  n=0
  while [ $n -lt 3 ]; do
    if [ "$(avail)" -ge "$1" ]; then n=$((n+1)); else n=0; fi
    sleep 20
  done
}
stamp() { date "+%m-%d %H:%M:%S"; }
hold() {  # 有 PAUSE 檔就停在這裡，直到檔案被刪掉
  [ -f $A/PAUSE ] || return 0
  echo "$(stamp) paused, checkpoint: $(cat $A/ckpt.json 2>/dev/null || echo none)"
  while [ -f $A/PAUSE ]; do sleep 15; done
  echo "$(stamp) pause lifted"
}

# 訓練：峰值約 47 GB，所以等到空閒 60 GB 以上；最多重試 40 次
try=0
until [ -f $A/adapters.safetensors ]; do
  hold
  try=$((try+1))
  [ $try -gt 40 ] && { echo "$(stamp) GAVE UP after 40 attempts"; exit 1; }
  wait_free 60
  [ -f $A/PAUSE ] && { try=$((try-1)); continue; }  # 等記憶體時被要求暫停
  echo "$(stamp) attempt $try starts, free $(avail) GB, checkpoint: $(cat $A/ckpt.json 2>/dev/null || echo none)"
  $PY connect6.train_lora --data data/connect6/sft_$N --adapter-path $A \
    --iters $ITERS --report 50 --eval-every $EVAL --resume >> $R/train_$N.log 2>&1
  code=$?
  echo "$(stamp) attempt $try ended with code $code: $(grep -E 'Error|total ' $R/train_$N.log | tail -1 | cut -c1-160)"
  [ -f $A/PAUSE ] && try=$((try-1))  # 暫停不算失敗
done
echo "$(stamp) TRAINING DONE"

run_eval() {  # $1 = 輸出檔，其餘是模組與選項；失敗就重試（評分約需 16 GB）
  out=$1; shift
  k=0; ok=0
  while [ $ok -eq 0 ]; do
    hold
    k=$((k+1))
    [ $k -gt 10 ] && { echo "$(stamp) GAVE UP on $out"; return 1; }
    wait_free 26
    $PY "$@" --adapter-path $A --out "$out" > "${out%.jsonl}.log" 2>&1 && ok=1
    echo "$(stamp) $out try $k: $(tail -2 "${out%.jsonl}.log" | cut -c1-200 | tr '\n' ' ')"
  done
}
run_eval $R/dev_$N.jsonl connect6.eval_dev
run_eval $R/${N}_all.jsonl connect6.evaluate --max-tokens 300
run_eval $R/${N}_v2.jsonl connect6.evaluate --max-tokens 300 --test data/connect6/test_v2.jsonl
run_eval results/general/$N.jsonl connect6.eval_general

run_eval "$R/early_v3_$N.jsonl" connect6.eval_dev --data data/connect6/early_v3.jsonl --max-tokens 300 || exit 1
run_eval "$R/games_$N.jsonl" connect6.play_llm --games 40 --seed 0 --max-tokens 300 || exit 1
echo "$(stamp) ALL DONE"
