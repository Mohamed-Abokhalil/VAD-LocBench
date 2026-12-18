#!/bin/bash
# Teacher ablations on the UCF VALIDATION split (anomalous videos; teacher quality = val Within/Macro).
# Runs serially (one VLM on the GPU at a time). Readout ablation: '_dec' caches are written by every run.
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
P=python
$P scripts/vlm_teacher.py --ds ucf --split val --only-anom --class-prompt            # W8 cls (+dec)
$P scripts/vlm_teacher.py --ds ucf --split val --only-anom                           # W8 generic (+dec)
$P scripts/vlm_teacher.py --ds ucf --split val --only-anom --class-prompt --W 4
$P scripts/vlm_teacher.py --ds ucf --split val --only-anom --class-prompt --W 16
until [ -f data/raw/hf_models/Qwen3-VL-8B-Instruct/config.json ] && grep -q VLM8B_DL_DONE logs/dl_vlm8b.out; do sleep 60; done
$P scripts/vlm_teacher.py --ds ucf --split val --only-anom --class-prompt --model Qwen3-VL-8B-Instruct --batch 4
echo VLM_ABLATION_DONE
