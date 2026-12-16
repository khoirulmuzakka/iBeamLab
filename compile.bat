@echo off
setlocal
pushd "%~dp0" || exit /b 1
python "tools\build_local.py" %*
set "ibeamlab_exit=%errorlevel%"
popd
exit /b %ibeamlab_exit%
