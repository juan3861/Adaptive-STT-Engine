@echo off
setlocal
set PYTHONIOENCODING=utf-8
pushd "F:\ADAPTIVE_STT_ENGINE"
python "F:\ADAPTIVE_STT_ENGINE\cli.py" %*
set EXIT_CODE=%ERRORLEVEL%
popd
exit /b %EXIT_CODE%
