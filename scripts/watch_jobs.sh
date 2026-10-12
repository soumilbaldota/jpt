#!/usr/bin/env bash
# Event stream for the Monitor tool: Slurm state changes of jpt-* jobs, plus key log lines.
cd "$(dirname "$0")/.."
declare -A last
declare -A seen
while true; do
  cur=$(squeue -u "$USER" -h -o "%i %j %T %N" 2>/dev/null | grep " jpt-" || true)
  for id in "${!last[@]}"; do
    if ! grep -q "^$id " <<<"$cur"; then
      st=$(sacct -j "$id" -n -X -o State,ExitCode 2>/dev/null | head -1 | xargs)
      echo "job $id ended: $st"; unset "last[$id]"
    fi
  done
  while read -r id name st node; do
    [ -z "$id" ] && continue
    if [ "${last[$id]:-}" != "$st" ]; then echo "job $id $name -> $st ${node}"; last[$id]=$st; fi
  done <<<"$cur"
  for f in results/logs/slurm/jpt-*.out; do
    [ -f "$f" ] || continue
    n=$(wc -l < "$f"); s=${seen[$f]:-0}
    if [ "$n" -gt "$s" ]; then
      tail -n +$((s + 1)) "$f" | grep -E --line-buffered "Traceback|Error|error:|FAILED|AGREEMENT|saved |complete|SKIPPED|server up|fingerprint:|sensor check|steady:|worker done|CUDA|out of memory|Killed" | sed "s|^|$(basename "$f"): |" | head -20
      seen[$f]=$n
    fi
  done
  sleep 30
done
