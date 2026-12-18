#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
for ds in sh ucf xd; do for s in 0 1 2 3 4; do
  [ -f results/lf_m0last_${ds}_s$s/metrics_$ds.json ] && continue
  bash scripts/gpu_lock.sh "python scripts/run_lf_final_iter.py --ds $ds --seed $s > logs/lf_m0last_${ds}_s$s.log 2>&1"
  tail -n 1 logs/lf_m0last_${ds}_s$s.log
done; done
echo LF_LAST_DONE
