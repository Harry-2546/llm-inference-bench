#!/usr/bin/env bash
# runmini.sh LABEL : wait for :8036 ready and workers pinned on PC2, then run one mini and print pooled step.
set -u
L=$1
S="$(dirname "$0")"
ssh -o BatchMode=yes ${PC2:-user@pc2} 'for i in $(seq 1 90); do curl -s -m 3 localhost:8037/v1/models | grep -q qwen && break; sleep 10; done; curl -s -m 3 localhost:8037/v1/models | grep -q qwen || { echo NOT READY; exit 1; }; for i in $(seq 1 12); do ~/evals/v4exp/pinwatch8037.sh >/dev/null; ~/evals/v4exp/pinwatch8037.sh --check >/dev/null && break; sleep 15; done; ~/evals/v4exp/pinwatch8037.sh --check | head -1; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | tr "\n" " "; echo' || exit 1
cd "${HERMES_BENCH:-../hermes}"
D=runs/v4-$L-$(date +%Y%m%d_%H%M)
bash run-formal-20261202-p8037.sh --mini "$D" 2>&1 | grep -E "ALL DONE|STOP|FAIL|single peak" | tail -3; grep -h "traffic guard" "$D"/*/run*.log "$D"/*.log 2>/dev/null | grep -o "foreign.: [0-9]*" | sort | uniq -c
python -I "$S/mstep.py" "$D"
