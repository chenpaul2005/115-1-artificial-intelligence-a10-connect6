#!/bin/sh
# 在 Project/ 執行 caffeinate -i sh eval_v3.sh，等主要評分完成後再依序載入模型。
set -eu
export HF_HUB_OFFLINE=1
P=.venv-mlx/bin/python
R=results/connect6
N=list_v3scan_2000
A=models/adapters/$N
guard=$R/guard_$N.log
while ! grep -q 'ALL DONE' "$guard"; do
    if grep -q 'GAVE UP' "$guard"; then exit 1; fi
    sleep 60
done
wait_memory() {
    while :; do
        free=$(vm_stat | awk '/Anonymous pages/{a=$3} /Pages purgeable/{p=$3} /Pages wired down/{w=$4} /occupied by compressor/{c=$5} END{if (a && w) print int(128-(a-p+w+c)*16384/2^30); else print 0}')
        if [ "$free" -ge 26 ] && [ ! -f "$A/PAUSE" ]; then return; fi
        sleep 30
    done
}
wait_memory
"$P" -u -m connect6.play_llm --adapter-path "$A" --games 40 --seed 0 --max-tokens 300 \
    --out "$R/games_$N.jsonl" > "$R/games_$N.log" 2>&1
tail -3 "$R/games_$N.log"
for name in list_v2scan_2000 "$N"; do
    wait_memory
    out=$R/early_v3_$name
    "$P" -u -m connect6.eval_dev --adapter-path "models/adapters/$name" \
        --data data/connect6/early_v3.jsonl --max-tokens 300 --out "$out.jsonl" > "$out.log" 2>&1
    tail -4 "$out.log"
done
