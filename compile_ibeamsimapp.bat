@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "IBEAMSIM_BUILD=%CD%\build\ibeamsim-gui"
set "IBEAMSIM_BUNDLE=%IBEAMSIM_BUILD%\Release"
set "IBEAMSIM_STOPPING=%IBEAMSIM_BUNDLE%\physics_data\stopping"
set "IBEAMSIM_MINION=%CD%\.dependencies\minion\2.0.1\Release"

powershell -NoProfile -Command "$app = Join-Path $env:IBEAMSIM_BUNDLE 'iBeamSim.exe'; if (Get-Process -Name iBeamSim -ErrorAction SilentlyContinue | Where-Object Path -eq $app) { exit 1 }"
if errorlevel 1 (
    echo Close iBeamSim before rebuilding its Release executable.
    goto :failed
)

if not defined Minion_DIR if not defined CMAKE_PREFIX_PATH if not exist "%IBEAMSIM_MINION%\lib\cmake\Minion\MinionConfig.cmake" (
    python tools\build_minion.py --prefix "%IBEAMSIM_MINION%" --config Release
    if errorlevel 1 goto :failed
)

call ibeamsim_gui\compile.bat Release --fresh
if errorlevel 1 goto :failed

for %%F in (iBeamSim.exe template.isim ibeamsim_docs.pdf Qt6Widgets.dll Qt6Network.dll platforms\qwindows.dll minion.dll msvcp140.dll msvcp140_atomic_wait.dll vcruntime140_1.dll) do (
    if not exist "%IBEAMSIM_BUNDLE%\%%F" (
        echo Missing installer runtime file: %%F
        goto :failed
    )
)
for %%F in (CHU_CORR.DAT YANG_COEFF.DAT SCOEF.95A SCOEF.95B STOPH.DAT STOPHE.DAT) do (
    if not exist "%IBEAMSIM_STOPPING%\%%F" (
        echo Missing installer stopping data: %%F
        goto :failed
    )
)

powershell -NoProfile -Command "$app = Join-Path $env:IBEAMSIM_BUNDLE 'iBeamSim.exe'; $process = Start-Process -FilePath $app -ArgumentList '--smoke-test' -WindowStyle Hidden -Wait -PassThru; exit $process.ExitCode"
if errorlevel 1 (
    echo The iBeamSim smoke test failed.
    goto :failed
)

echo Release bundle ready. Open installer.iss in Inno Setup or run ISCC.exe installer.iss.
popd
exit /b 0

:failed
popd
exit /b 1
