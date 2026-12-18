#!/bin/bash
# LF-MIL + VLM teacher on ShanghaiTech (CLIP, frozen M1 recipe; 5 seeds; test scored once per run)
cd "$(dirname "$0")/../src"
export PYTHONUTF8=1
T=data/vlm_cache/Qwen3-VL-4B-Instruct/sh_W8_F4
for bb in clip i3d; do for s in 0 1 2 3 4; do
  exp=lf_m1${bb/clip/}_sh_s$s
  [ -f ../results/$exp/metrics_sh.json ] && continue
  echo "=== $exp $(date)"
  python -m vadlf.train.train_lf --config configs/lf_sh.yaml --seed $s --exp $exp --n-boot 1000 --set mode=mil tta_crops=true bb=$bb vlm_teacher=$T w_vrank=1 vrank_on=a 2>&1 | grep -E "^final|Error|Traceback" | tail -2
done; done
echo QUEUE_LF_SH_T_DONE
