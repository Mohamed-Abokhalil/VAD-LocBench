#!/bin/bash
cd "$(dirname "$0")/.."
for ds in ucf xd; do for s in 0 1 2; do
  echo "=== $ds s$s $(date)"; PYTHONUTF8=1 python scripts/run_vadclip_train.py --ds $ds --seed $s 2>&1 | tail -15
done; done
echo QUEUE_VADCLIP_DONE
