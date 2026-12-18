#!/bin/bash
cd "$(dirname "$0")/../data/raw/desc_ckpt"
for id in 11Vn3FE9kS3FK09HK2VOvE_Vxxi65HzgY 1F7Pa8-Nl0I47jHus_r4BJwS7b2HwLIrx 1O-_7LscNeYeJlLm-p8YmICq3LV_DELnJ 1R7X_LQUoqwgbIZAKUuoNEl1dRTk6zZGl; do
  for t in 1 2 3 4 5; do python -m gdown --continue $id -O "$id.pth" 2>&1 | tail -1 && [ -s "$id.pth" ] && break; sleep 30; done
done
ls -la; echo DESC_DL_DONE
