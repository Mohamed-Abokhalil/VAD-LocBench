#!/bin/bash
cd "$(dirname "$0")/../src"; export PYTHONUTF8=1
T=data/vlm_cache/Qwen3-VL-4B-Instruct/W8_F4_cls
for s in 0 1 2 3 4; do
  [ -f ../results/lf_m1_ucf_s$s/metrics_ucf.json ] && continue
  echo "=== M1 ucf s$s $(date)"
  python -m vadlf.train.train_lf --config configs/lf_ucf.yaml --seed $s --exp lf_m1_ucf_s$s --n-boot 1000 --set mode=mil tta_crops=true vlm_teacher=$T w_vrank=1 vrank_on=a 2>&1 | grep -E "^final|Error" | tail -2
done
echo QUEUE_M1_DONE
