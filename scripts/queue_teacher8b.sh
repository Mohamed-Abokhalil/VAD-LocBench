#!/bin/bash
# Qwen3-VL-8B teacher on UCF-Crime and XD-Violence training videos (class-conditioned prompt, same W/F/readout
# as the 4B teacher), then distillation into LF-MIL (5 seeds), VadCLIP† and DSANet† (3 seeds) with the unchanged protocol.
# Resumable: every step is skipped if its output exists (teacher caches are per video). GPU wall time per step is logged
# to logs/teacher8b_gpu.tsv (strictly serial GPU through scripts/gpu_lock.sh).
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
M=Qwen3-VL-8B-Instruct
LOG=logs/teacher8b_gpu.tsv
[ -f $LOG ] || printf "step\tstart\tend\tseconds\n" > $LOG
run() {   # run NAME DONE_FILE CMD
  local name=$1 done=$2; shift 2
  [ -e "$done" ] && { echo "skip $name"; return; }
  local t0=$(date +%s); local s0=$(date '+%F %T')
  bash scripts/gpu_lock.sh "$*"
  local t1=$(date +%s)
  printf "%s\t%s\t%s\t%s\n" "$name" "$s0" "$(date '+%F %T')" "$((t1 - t0))" >> $LOG
  echo "done $name $((t1 - t0))s"
}
for ds in ucf xd; do
  pre=$([ $ds = ucf ] && echo "" || echo "xd_")
  T=data/vlm_cache/$M/${pre}W8_F4_cls
  run "teacher8b_$ds" $T/done_train.flag "python scripts/vlm_teacher.py --ds $ds --split train --only-anom --class-prompt --model $M --batch 4 >> logs/vlm8b_$ds.out 2>&1 && touch $T/done_train.flag"
  [ -f $T/done_train.flag ] || { echo "teacher $ds failed"; exit 1; }
  for s in 0 1 2 3 4; do
    run "lf_m1b8_${ds}_s$s" results/lf_m1b8_${ds}_s$s/metrics_$ds.json "python scripts/run_lf_teacher_variant.py --ds $ds --seed $s --teacher $T --tag b8 > logs/lf_m1b8_${ds}_s$s.log 2>&1"
  done
  for m in vadclip dsanet; do for s in 0 1 2; do
    run "plug_${m}_${ds}_T8b_s$s" results/plug_${m}_${ds}_T8b_s$s/metrics_$ds.json "python scripts/plugin_train.py --method $m --ds $ds --seed $s --teacher $T --tag 8b > logs/plug_${m}_${ds}_T8b_s$s.log 2>&1"
  done; done
done
echo TEACHER8B_ALL_DONE
