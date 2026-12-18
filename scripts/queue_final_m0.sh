#!/bin/bash
# Pre-registered final runs: M0 on ucf/xd/sh, M2 on xd; 5 seeds; test scored once.
cd "$(dirname "$0")/../src"
export PYTHONUTF8=1
for ds in ucf sh xd; do for s in 0 1 2 3 4; do
  [ -f ../results/lf_m0_${ds}_s$s/metrics_${ds}.json ] && continue
  echo "=== M0 $ds s$s $(date)"
  python -m vadlf.train.train_lf --config configs/lf_$ds.yaml --seed $s --exp lf_m0_${ds}_s$s --n-boot 1000 --set mode=mil tta_crops=true 2>&1 | grep -E "^final|^_mil|Error" | tail -2
done; done
for s in 0 1 2 3 4; do
  [ -f ../results/lf_m2_xd_s$s/metrics_xd.json ] && continue
  echo "=== M2 xd s$s $(date)"
  python -m vadlf.train.train_lf --config configs/lf_xd.yaml --seed $s --exp lf_m2_xd_s$s --n-boot 1000 --set mode=mil tta_crops=true bb=clip+vggish 2>&1 | grep -E "^final|Error" | tail -2
done
echo QUEUE_M0_DONE
