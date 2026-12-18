#!/bin/bash
cd "$(dirname "$0")/../src"; export PYTHONUTF8=1
for s in 0 1 2 3 4; do
  [ -f ../results/lf_m0i3d_sh_s$s/metrics_sh.json ] && continue
  echo "=== M0-I3D sh s$s $(date)"
  python -m vadlf.train.train_lf --config configs/lf_sh.yaml --seed $s --exp lf_m0i3d_sh_s$s --n-boot 1000 --set mode=mil tta_crops=true bb=i3d 2>&1 | grep -E "^final|Error" | tail -2
done
echo QUEUE_SHI3D_DONE
