#!/bin/bash
# Saliency-based variants scored on OFFICIAL test GT (post-freeze test-set ANALYSIS, not model selection).
# Same protocol as M0 (queue_final_m0.sh) + the variant switches used in validation sweep ucf_v4.
cd "$(dirname "$0")/../src"
export PYTHONUTF8=1
for ds in ucf xd sh; do for v in cmil resc; do for s in 0 1 2; do
  exp=probe_${v}_${ds}_s$s
  [ -f ../results/$exp/metrics_${ds}.json ] && continue
  if [ $v = cmil ]; then sets="mode=add w_rank=0 w_cmil=1 tta_crops=true"; else sets="mode=add w_rank=0 l_input=center w_lmil=1 tta_crops=true"; fi
  echo "=== $exp $(date)"
  python -m vadlf.train.train_lf --config configs/lf_$ds.yaml --seed $s --exp $exp --n-boot 0 --set $sets 2>&1 | grep -E "^final|Error|Traceback" | tail -3
done; done; done
echo QUEUE_PROBE_DONE
