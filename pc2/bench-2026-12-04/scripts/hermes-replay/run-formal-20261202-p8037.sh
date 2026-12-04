#!/usr/bin/env bash
# COPY of run-formal-20261202.sh with port 8036 -> 8037 (2026-12-03, for test containers isolated from local Hermes). Nothing else changed.
# Formal Hermes-shape run on np8f2 (2026-12-02 plan). Five rounds (mini: four), one after
# another, output cap drawn from the real output histogram. Stops before the
# next round when the traffic guard saw foreign requests or the loader failed.
# Stop live Hermes sessions and cron before starting.
#
#   bash run-formal-20261202.sh [--mini] [OUT_ROOT]
#
# Before round 0: pin check on PC2 (pinB-watch.sh, stop when not pinned).
# Round 0 (both modes): ~/evals/bench/quick.py on PC2, the standard speed probe
#   behind the production numbers (11-30: single 725.4, 8-way 2,940 tok/s, 16K
#   prefill 14,330 tok/s). About 1.5 minutes, 21 requests.
#
# full : n=30 per source. Mode B on local,cron,gui,telegram, Mode A on
#        local,cron,gui,subagent. About 2 hours (estimate).
# --mini: the same rounds without B3-warm-c2 (2 streams), n=5, local only
#        (69% of production calls).
#        20 measured calls plus quick.py. The 12-02 18:08 mini run took 5 min
#        with five rounds, so about 4 minutes now (under 10). n=5 is
#        the gate minimum, so a mini run can PASS, but its numbers are a
#        smoke check, not results to quote.
set -u
cd "$(dirname "$0")"
MINI=0
if [ "${1:-}" = "--mini" ]; then MINI=1; shift; fi
if [ "$MINI" = 1 ]; then
  N=${MINI_N:-5}; SRC_B=local; SRC_A=local; TAG=mini  # MINI_N override added 2026-12-04
else
  N=30; SRC_B=local,cron,gui,telegram; SRC_A=local,cron,gui,subagent; TAG=formal
fi
ROOT="${1:-runs/$TAG-$(date +%Y%m%d_%H%M)}"
P=../data/workload_profile-v2.json
# --prefix-tag: warm rounds of this run rebuild the same prefixes, so B4's
# (and B3's) primers hit what B1 left in the cache instead of prefilling again.
# Cold ignores it. A new tag per run keeps runs apart.
B=(--base-url http://${PC2_HOST:-pc2}:8037/v1 --model vllm/qwen3.8-flash-next --profile "$P" --n "$N" --out-cap sample
   --prefix-tag "$(basename "$ROOT")")
mkdir -p "$ROOT"
LOG="$ROOT/run.log"
T0=$(date +%s)
echo "=== $TAG run: n=$N, Mode B sources $SRC_B, Mode A sources $SRC_A, out $ROOT" | tee -a "$LOG"

PC2=${PC2:-user@pc2}
QUICK_REQS=21   # quick.py: warm-up 1 + single 2 + 8-way 2 x 8 + prefill 2
engine_done() {
  curl -s -m 10 http://${PC2_HOST:-pc2}:8037/metrics | \
    awk '/^vllm:request_success_total\{/ && /model_name="vllm\/qwen3.8-flash-next"/ {s+=$NF} END {printf "%d\n", s}'
}
engine_busy() {
  curl -s -m 10 http://${PC2_HOST:-pc2}:8037/metrics | \
    awk '/^vllm:num_requests_(running|waiting)\{/ && /model_name="vllm\/qwen3.8-flash-next"/ {s+=$NF} END {printf "%d\n", s}'
}

quick_round() {
  name=quick; mkdir -p "$ROOT/$name"
  label="hermes-$TAG-$(date +%m%d%H%M)"
  echo "=== $name start $(date '+%F %T %Z') label $label" | tee -a "$LOG"
  busy=$(engine_busy)
  if [ "$busy" != 0 ]; then
    echo "=== STOP before $name: engine busy ($busy running/waiting), someone else is using it" | tee -a "$LOG"; exit 1
  fi
  d0=$(engine_done)
  # taskset: quick.py runs on PC2 itself, keep the client off the vLLM worker cores (6, 8-19)
  ssh -o BatchMode=yes -o ConnectTimeout=10 $PC2 "cd ~/evals/bench && BENCH_URL=http://localhost:8037 taskset -c 0-5 python3 quick.py $label" >"$ROOT/$name/quick.out" 2>&1
  rc=$?
  sleep 2
  d1=$(engine_done); delta=$(( d1 - d0 )); foreign=$(( delta > QUICK_REQS ? delta - QUICK_REQS : 0 ))
  ssh -o BatchMode=yes -o ConnectTimeout=10 $PC2 "grep '\"label\": \"$label\"' ~/evals/bench/results.jsonl | tail -1" >"$ROOT/$name/quick.json" 2>/dev/null
  echo "    $(grep '^== ' "$ROOT/$name/quick.out")" | tee -a "$LOG"
  echo "    reference 11-30 np8f2: single peak 725.4 | 8-way peak 2940 | prefill 16K 14330 tok/s" | tee -a "$LOG"
  echo "    traffic guard: sent $QUICK_REQS, engine finished $delta, foreign $foreign" | tee -a "$LOG"
  echo "=== $name end $(date '+%F %T %Z') rc=$rc elapsed=$(( $(date +%s) - T0 ))s" | tee -a "$LOG"
  if [ "$rc" != 0 ] || [ "$foreign" != 0 ] || ! grep -q '^== ' "$ROOT/$name/quick.out"; then
    echo "=== STOP after $name: rc=$rc foreign=$foreign (live traffic or failure)" | tee -a "$LOG"; exit 1
  fi
}

round() {
  name="$1"; desc="$2"; shift 2
  echo "=== $name start $(date '+%F %T %Z') ($desc)" | tee -a "$LOG"
  python perf-bench_hermes_replay.py "${B[@]}" "$@" --out-dir "$ROOT/$name" >>"$LOG" 2>&1
  rc=$?
  python perf-bench_report.py --raw "$ROOT/$name/raw.jsonl" --profile "$P" --json "$ROOT/$name/report.json" >>"$LOG" 2>&1
  verdict=$(python -I -c "import json,sys; print(json.load(open(sys.argv[1]))['verdict'])" "$ROOT/$name/report.json" 2>/dev/null || echo none)
  echo "=== $name end $(date '+%F %T %Z') replay_rc=$rc verdict=$verdict elapsed=$(( $(date +%s) - T0 ))s" | tee -a "$LOG"
  foreign=$(python -I -c "import json,sys; g=json.load(open(sys.argv[1])).get('traffic_guard') or {}; print(g.get('foreign',0)+g.get('busy_at_end',0))" "$ROOT/$name/meta.json" 2>/dev/null || echo 1)
  if [ "$rc" != 0 ] || [ "$foreign" != 0 ]; then
    echo "=== STOP after $name: replay_rc=$rc foreign=$foreign (live traffic or failure)" | tee -a "$LOG"
    exit 1
  fi
}

pin_check() {
  # A (12-02): make sure the vLLM worker threads are pinned before measuring.
  # pinB-watch.sh runs pinB.sh only when a thread is off, and moves the
  # pc2dash panes to CPUs 0-5. Cron runs the same script every minute (B).
  ssh -o BatchMode=yes -o ConnectTimeout=10 $PC2 "~/evals/clk/pinB-watch.sh && ~/evals/clk/pinB-watch.sh --check" >"$ROOT/pin.txt" 2>&1
  rc=$?
  echo "=== pin check rc=$rc: $(tr '
' ' ' < "$ROOT/pin.txt")" | tee -a "$LOG"
  if [ "$rc" != 0 ]; then
    echo "=== STOP: vLLM workers are not pinned (see pin.txt)" | tee -a "$LOG"; exit 1
  fi
}

pin_check
quick_round
# round names (12-02): B = synthetic Hermes shape, A = real state.db skeletons,
# number = order within the mode, warm = prefix cached, cold = no cache,
# cN = N streams at once. --mini skips B3-warm-c2 (12-02): 1 stream is
# production's common case and 3 streams its peak. Names are the same in both
# modes, so a mini round compares directly with the formal round of that name.
# Old names in runs/ before 12-02 19:00: B-warm-c1 B-cold-c1 B-warm-c2 B-warm-c3 A-warm-c1.
round B1-warm-c1 "Mode B, warm, 1 stream (was B-warm-c1)" --arm warm --sources "$SRC_B"
round B2-cold-c1 "Mode B, cold, 1 stream (was B-cold-c1)" --arm cold --sources "$SRC_B"
if [ "$MINI" = 0 ]; then
  round B3-warm-c2 "Mode B, warm, 2 streams at once (was B-warm-c2)" --arm warm --sources "$SRC_B" --concurrency 2
fi
round B4-warm-c3 "Mode B, warm, 3 streams at once (was B-warm-c3)" --arm warm --sources "$SRC_B" --concurrency 3
round A1-warm-c1 "Mode A, warm, 1 stream (was A-warm-c1)" --arm warm --sources "$SRC_A" --skeletons ../data/workload_skeletons-db.json
echo "=== ALL DONE $(date '+%F %T %Z') total $(( $(date +%s) - T0 ))s" | tee -a "$LOG"
