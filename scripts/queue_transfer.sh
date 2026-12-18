#!/bin/bash
cd "$(dirname "$0")/.."; export PYTHONUTF8=1
for m in vadclip dsanet; do
  M=$([ $m = vadclip ] && echo "VadCLIP" || echo "DSANet")
  python scripts/infer_clipvad.py --method $m --ds ucf --tgt xd --ckpt "${VAD_DATA_ROOT:-external}/$M/model/model_ucf.pth" --exp transfer_ckpt_${m}_ucf2xd
  python scripts/infer_clipvad.py --method $m --ds xd --tgt ucf --ckpt "${VAD_DATA_ROOT:-external}/$M/model/model_xd.pth" --exp transfer_ckpt_${m}_xd2ucf
done
python scripts/reeval_all.py --filter transfer_ckpt
echo QUEUE_TRANSFER_DONE
