@echo off
setlocal
set TF_ENABLE_ONEDNN_OPTS=0
set KMP_DUPLICATE_LIB_OK=TRUE
set OMP_NUM_THREADS=1
set CUDA_VISIBLE_DEVICES=-1
cd /d "%~dp0"
.venv\Scripts\python.exe app.py
pause
