#!/usr/bin/env bash
# mini2.sh LABEL : quick.py + 24 picked formal requests (12 B1-warm, 12 A1-warm, data/mini2_pick-20261204.json) on :8037, c1.
# Picked requests always hit their output cap and had steady acceptance across runs. Reports pooled step, acc, eq tok/s.
set -u
L=$1; S="$(dirname "$0")"
ssh -o BatchMode=yes ${PC2:-user@pc2} '~/evals/v4exp/pinwatch8037.sh >/dev/null; ~/evals/v4exp/pinwatch8037.sh --check | head -1'
cd "${HERMES_BENCH:-../hermes}"
ROOT=runs/mini2-$L-$(date +%Y%m%d_%H%M); mkdir -p "$ROOT/quick"; P=../data/workload_profile-v2.json; K=../data/mini2_pick-20261204.json
ssh -o BatchMode=yes ${PC2:-user@pc2} "cd ~/evals/bench && BENCH_URL=http://localhost:8037 taskset -c 0-5 python3 quick.py mini2-$L" > "$ROOT/quick/quick.out" 2>&1
grep "^== " "$ROOT/quick/quick.out"
B=(--base-url http://${PC2_HOST:-pc2}:8037/v1 --model vllm/qwen3.8-flash-next --profile "$P" --n 30 --out-cap sample --prefix-tag "$(basename "$ROOT")" --pick "$K")
python perf-bench_hermes_replay.py "${B[@]}" --mode B --arm warm --sources local,cron,gui,telegram --out-dir "$ROOT/B1-warm-c1" > "$ROOT/run.log" 2>&1 || echo "B1 rc=$?"
python perf-bench_hermes_replay.py "${B[@]}" --mode A --arm warm --sources local,cron,gui,subagent --skeletons ../data/workload_skeletons-db.json --out-dir "$ROOT/A1-warm-c1" >> "$ROOT/run.log" 2>&1 || echo "A1 rc=$?"
grep -h "traffic guard" "$ROOT/run.log" | grep -o "foreign.: [0-9]*" | tr "\n" " "; echo
python -I "$S/mstat.py" "$ROOT"
