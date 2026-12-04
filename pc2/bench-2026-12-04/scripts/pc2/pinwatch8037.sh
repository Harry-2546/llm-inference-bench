#!/bin/bash
# pinB-watch.sh (2026-12-02): keep the vLLM worker threads pinned after any
# container restart. Run by the user's crontab every minute.
#
#   1. find the four VLLM::Worker_TP<g> processes through nvidia-smi (same way
#      as pinB.sh). None running: nothing to do.
#   2. wait until :8036 answers /v1/models (do not pin a server still loading).
#   3. pinned means: TP<g> main thread on CPU 8+2g, every WorkerA* thread of
#      TP<g> on CPU 16+g. If any thread is off, run pinB.sh once and log it.
#   4. move the pc2dash panes (pc2speed, pc2vlog, nvtop, btop, tmux) to CPUs
#      0-5 so they never run on a worker core. Only the user's own processes,
#      no sudo needed.
#
#   pinB-watch.sh --check   report only, change nothing (exit 0 pinned, 1 not)
#
# Log: ~/evals/clk/pinB-watch.log (one line per action, nothing when all is fine).
# Remove: crontab -e and delete the pinB-watch line.
LOG=~/evals/v4exp/pinwatch8037.log
PIN=~/evals/clk/pinB.sh
CHECK=0
[ "${1:-}" = "--check" ] && CHECK=1
export PATH=/usr/local/bin:/usr/bin:/bin
log() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" >> "$LOG"; }

apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
echo "$apps" | grep -q "VLLM::Worker_TP0" || { [ $CHECK = 1 ] && echo "no vLLM workers running"; exit 0; }
curl -sf -m 3 http://localhost:8037/v1/models >/dev/null || { [ $CHECK = 1 ] && echo ":8036 not answering yet"; exit 0; }

off=""
for g in 0 1 2 3; do
  P=$(echo "$apps" | awk -F', ' -v t="VLLM::Worker_TP$g" '$2==t{print $1}')
  [ -z "$P" ] && { off="$off TP$g:missing"; continue; }
  m=$(taskset -pc "$P" 2>/dev/null | sed 's/.*: //')
  [ "$m" = "$((8 + 2 * g))" ] || off="$off TP$g:main=$m"
  for t in $(ls /proc/$P/task 2>/dev/null); do
    grep -q '^WorkerA' /proc/$P/task/$t/comm 2>/dev/null || continue
    a=$(taskset -pc "$t" 2>/dev/null | sed 's/.*: //')
    [ "$a" = "$((16 + g))" ] || { off="$off TP$g:async=$a"; break; }
  done
done

dash=""
# the pane programs, plus the tmux server and each pane's restart loop, so a
# program restarted by its loop inherits 0-5 instead of all cores
tpids=$(tmux display -p '#{pid}' 2>/dev/null; tmux list-panes -a -F '#{pane_pid}' 2>/dev/null)
for p in $(pgrep -u "$USER" -x pc2speed; pgrep -u "$USER" -x pc2vlog; pgrep -u "$USER" -x nvtop; pgrep -u "$USER" -x btop) $tpids; do
  a=$(taskset -pc "$p" 2>/dev/null | sed 's/.*: //')
  [ -n "$a" ] && [ "$a" != "0-5" ] && dash="$dash $p=$(tr -dc 'A-Za-z0-9._-' < /proc/$p/comm 2>/dev/null)"
done

if [ $CHECK = 1 ]; then
  echo "workers: ${off:- pinned}"
  echo "pc2dash off 0-5: ${dash:- none}"
  [ -z "$off" ]; exit $?
fi

if [ -n "$off" ]; then
  out=$("$PIN" 2>&1); rc=$?
  log "unpinned:$off -> pinB.sh rc=$rc $out"
fi
for x in $dash; do
  taskset -a -pc 0-5 "${x%%=*}" >/dev/null 2>&1 && log "pc2dash ${x#*=} pid ${x%%=*} -> CPUs 0-5"
done
exit 0
