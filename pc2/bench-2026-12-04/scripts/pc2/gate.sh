#!/usr/bin/env bash
# gate.sh LABEL : short quality gate against :8037 (gsm8k 250, wikitext 256x100, needle 32K/128K x 3 depths).
# Output ~/evals/v4exp/gate/LABEL/. Client pinned to CPUs 0-5.
set -u
L=$1; O=~/evals/v4exp/gate/$L; mkdir -p $O; cd ~/evals
export PYTHONIOENCODING=utf-8
P="taskset -c 0-5 .venv/bin/python quick_eval.py --base http://localhost:8037/v1"
$P --out $O --only gsm8k --conc 4 > $O/gen.log 2>&1; mv $O/summary.json $O/summary-gen.json
$P --out $O --only wikitext --wt-len 256 --wt-n 100 --conc 1 > $O/wt.log 2>&1; mv $O/summary.json $O/summary-wt.json
grep -h "\"acc\"\|\"ppl\"" $O/summary-gen.json $O/summary-wt.json | tr -d " \n"; echo
PORT=8037 taskset -c 0-5 python3 ~/evals/upstream/needle5.py gate-$L 32000,128000 > $O/needle.out 2>&1; tail -8 $O/needle.out
