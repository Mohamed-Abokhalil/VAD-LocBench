#!/bin/bash
# Plug-in queue: args = list of "method ds seed flags..." jobs separated by ';'
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
IFS=';' read -ra JOBS <<< "$1"
for j in "${JOBS[@]}"; do
  echo "=== $j $(date)"
  set -- $j
  python scripts/plugin_train.py --method $1 --ds $2 --seed $3 "${@:4}" 2>&1 | grep -E "^plug_|^done|Error|Traceback|epoch 10" | tail -4
done
echo QUEUE_PLUGIN_DONE
