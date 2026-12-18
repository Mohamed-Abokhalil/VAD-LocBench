@echo off
set PY=python
cd /d %~dp0..\data\raw\ucf_i3d_rtfm
%PY% -m gdown --folder https://drive.google.com/drive/folders/1QCBTDUMBXYU9PonPh1TWnRtpTKOX-fxr -O test --remaining-ok
%PY% -m gdown 16LumirTnWOOu8_Uh7fcC7RWpSBFobDUA -O train_i3d_archive --continue
echo DL_DONE
