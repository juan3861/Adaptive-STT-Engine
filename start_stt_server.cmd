@echo off
setlocal
set PYTHONIOENCODING=utf-8
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
cd /d "F:\ADAPTIVE_STT_ENGINE"
python "F:\ADAPTIVE_STT_ENGINE\cli.py" serve --host 127.0.0.1 --port 8095
