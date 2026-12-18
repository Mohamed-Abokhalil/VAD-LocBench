#!/bin/bash
cd "$(dirname "$0")/.."
for ds in sh ucf; do for s in 0 1 2; do
  echo "=== $ds s$s $(date)"; PYTHONUTF8=1 python scripts/run_rtfm.py --ds $ds --seed $s 2>&1 | grep -v Warning | tail -3
done; done
echo QUEUE_RTFM_DONE
