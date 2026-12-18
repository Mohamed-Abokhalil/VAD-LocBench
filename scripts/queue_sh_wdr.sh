#!/bin/bash
# ShanghaiTech runs for the pre-registered WDR selection rule (validation only; per-epoch weights kept; test not scored here)
cd "$(dirname "$0")/../src"
export PYTHONUTF8=1
for bb in clip i3d; do for s in 0 1 2 3 4; do
  exp=wdrsel_${bb}_sh_s$s
  [ -f ../results/$exp/train_log.json ] && continue
  echo "=== $exp $(date)"
  python -m vadlf.train.train_lf --config configs/lf_sh.yaml --seed $s --exp $exp --set mode=mil tta_crops=true bb=$bb skip_test=true save_epochs=true 2>&1 | grep -E "^VAL|Error|Traceback" | tail -2
done; done
echo QUEUE_SH_WDR_DONE
