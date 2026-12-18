#!/bin/bash
cd "$(dirname "$0")/../data/raw/avadclip"
../../../env/Scripts/gdown.exe --folder "https://drive.google.com/drive/folders/1FwVnaUKBUOPKVxsc_Rx0z7Sha2lp1Gmx" -O model; echo MODEL_RC=$?
../../../env/Scripts/gdown.exe --folder "https://drive.google.com/drive/folders/1BVzxEcBK8ND5Q4biRHPw6_qjVOt-167k" -O wav2clip; echo W2C_RC=$?
echo AVADCLIP_DL_DONE
