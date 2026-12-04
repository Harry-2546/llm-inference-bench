#!/usr/bin/env bash
# swapto.sh NAME [gen_variant args...] : stop whatever serves :8036 (np8f2 or v4*), create run_NAME.sh if args given, start it, wait ready.
set -u
N=$1; shift; PT=8037; [ "$N" = np8f2 ] && PT=8036
ssh -o BatchMode=yes ${PC2:-user@pc2} "cd ~/evals/v4exp; $( [ $# -gt 0 ] && printf 'python3 -I gen_variant.py %q' "$N"; for x in "$@"; do printf ' %q' "$x"; done; [ $# -gt 0 ] && echo ' || exit 1;' )"'
for c in $(docker ps --format "{{.Names}}" | grep -E "^(np8f2|v4[a-z0-9]*)$"); do docker stop $c >/dev/null && echo "stopped $c"; done
if [ "'"$N"'" = np8f2 ]; then docker start np8f2 >/dev/null; else docker rm '"$N"' >/dev/null 2>&1; sh run_'"$N"'.sh >/dev/null || exit 1; fi
echo "started '"$N"' $(TZ=America/New_York date +%T)"
for i in $(seq 1 ${WAITN:-120}); do
  curl -s -m 3 localhost:'"$PT"'/v1/models | grep -q qwen && { echo "ready $(TZ=America/New_York date +%T)"; break; }
  docker ps --format "{{.Names}}" | grep -qx '"$N"' || { echo EXITED; docker logs --tail 25 '"$N"' 2>&1 | cut -c1-300; exit 1; }
  sleep 5
done
curl -s -m 3 localhost:'"$PT"'/v1/models | grep -q qwen || { echo "NOT READY"; exit 1; }
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | tr "\n" " "; echo; free -g | awk "/Mem/{print \"host avail GB\", \$7}"'
