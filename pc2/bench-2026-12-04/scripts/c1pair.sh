#!/usr/bin/env bash
# c1pair.sh LABEL : formal-size B1-warm-c1 and A1-warm-c1 (n=30, all formal sources, seed 1) on :8037,
# same prompts as run-formal-20261202-p8037.sh, so results pair request by request with a formal run.
set -u
L=$1
ssh -o BatchMode=yes ${PC2:-user@pc2} '~/evals/v4exp/pinwatch8037.sh >/dev/null; ~/evals/v4exp/pinwatch8037.sh --check | head -1'
cd "${HERMES_BENCH:-../hermes}"
ROOT=runs/c1pair-$L-$(date +%Y%m%d_%H%M); mkdir -p "$ROOT"; P=../data/workload_profile-v2.json
B=(--base-url http://${PC2_HOST:-pc2}:8037/v1 --model vllm/qwen3.8-flash-next --profile "$P" --n 30 --out-cap sample --prefix-tag "$(basename "$ROOT")")
python perf-bench_hermes_replay.py "${B[@]}" --mode B --arm warm --sources local,cron,gui,telegram --out-dir "$ROOT/B1-warm-c1" > "$ROOT/run.log" 2>&1 || echo "B1 rc=$?"
python perf-bench_hermes_replay.py "${B[@]}" --mode A --arm warm --sources local,cron,gui,subagent --skeletons ../data/workload_skeletons-db.json --out-dir "$ROOT/A1-warm-c1" >> "$ROOT/run.log" 2>&1 || echo "A1 rc=$?"
grep -h "traffic guard" "$ROOT/run.log"
echo "$ROOT"
