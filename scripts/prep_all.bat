@echo off
set PYTHONUTF8=1
cd /d %~dp0..\src
python -m vadlf.data.prepare --ds xd
python -m vadlf.data.prepare --ds sh
python -m vadlf.data.prepare --ds ucf
echo PREP_DONE
