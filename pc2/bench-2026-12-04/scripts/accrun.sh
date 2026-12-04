#!/usr/bin/env bash
# accrun.sh LABEL [N] : acceptance-focused run. B1-warm-c1 and A1-warm-c1, local source, n=N (default 20),
# same seed every time so every variant sees the same prompts. Prints pooled step ms, acc/step, tok/s.
set -u
L=$1; N=${2:-20}
S="$(dirname "$0")"
W='~/evals/clk/pinB-watch.sh'; [ "${PORT:-8037}" = 8037 ] && W='~/evals/v4exp/pinwatch8037.sh'
ssh -o BatchMode=yes ${PC2:-user@pc2} "for i in \$(seq 1 12); do $W >/dev/null; $W --check >/dev/null && break; sleep 10; done; $W --check | head -1"
cd "${HERMES_BENCH:-../hermes}"
ROOT=runs/acc-$L-$(date +%Y%m%d_%H%M); mkdir -p "$ROOT"
P=../data/workload_profile-v2.json
curl -s http://${PC2_HOST:-pc2}:${PORT:-8037}/metrics | grep -E "^vllm:spec_decode_num_(drafts|accepted_tokens_per_pos)_total" > "$ROOT/metrics0.txt"
B=(--base-url http://${PC2_HOST:-pc2}:${PORT:-8037}/v1 --model vllm/qwen3.8-flash-next --profile "$P" --n "$N" --out-cap sample --prefix-tag "$(basename "$ROOT")")
python perf-bench_hermes_replay.py "${B[@]}" --mode B --arm warm --sources local --out-dir "$ROOT/B1-warm-c1" > "$ROOT/run.log" 2>&1 || echo "B1 rc=$?"
python perf-bench_hermes_replay.py "${B[@]}" --mode A --arm warm --sources local --skeletons ../data/workload_skeletons-db.json --out-dir "$ROOT/A1-warm-c1" >> "$ROOT/run.log" 2>&1 || echo "A1 rc=$?"
curl -s http://${PC2_HOST:-pc2}:${PORT:-8037}/metrics | grep -E "^vllm:spec_decode_num_(drafts|accepted_tokens_per_pos)_total" > "$ROOT/metrics1.txt"
ssh -o BatchMode=yes ${PC2:-user@pc2} "$W --check | head -1 | sed s/^/end-/"
grep -h "traffic guard" "$ROOT/run.log" | sed "s/^/  /"
python -I - "$ROOT" <<'PY'
import json, os, sys
d = sys.argv[1]; T = D = A = O = 0
for r in ("B1-warm-c1", "A1-warm-c1"):
    t = dd = aa = oo = 0
    for line in open(os.path.join(d, r, "raw.jsonl")):
        j = json.loads(line)
        if j.get("step_ms") is None or not j.get("spec_drafts"): continue
        t += j["wall"] - j["ttft"]; dd += j["spec_drafts"]; aa += j["spec_accepted"]; oo += j["spec_drafts"] + j["spec_accepted"]
    print(f"  {r}: step {1000*t/dd:.3f} ms  acc/step {aa/dd:.3f}  pooled {oo/t:.1f} tok/s  steps {dd}")
    T += t; D += dd; A += aa; O += oo
import re
def rd(f):
    m = {}
    for l in open(os.path.join(d, f)):
        k = re.search(r'position="(\d+)"', l); m["p" + k.group(1) if k else "drafts"] = float(l.split()[-1])
    return m
try:
    m0, m1 = rd("metrics0.txt"), rd("metrics1.txt"); nd = m1["drafts"] - m0["drafts"]
    print("  per-position accepted per step (metrics, includes nothing else if only this run hit the server): " + " ".join(f"{k}={(m1[k]-m0.get(k,0))/nd:.3f}" for k in sorted(m1) if k != "drafts"))
except Exception as e:
    print("  per-position: n/a", e)
print(f"ACCRUN {os.path.basename(d)}: step {1000*T/D:.3f} ms  acc/step {A/D:.3f}  pooled {O/T:.1f} tok/s  steps {D}")
PY
