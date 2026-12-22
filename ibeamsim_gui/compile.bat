@echo off
setlocal
set "SRC=%~dp0."
set "BUILD=%~dp0..\build\ibeamsim-gui"
set "CONFIG=%~1"
if not defined CONFIG set "CONFIG=Release"
set "FRESH_CONFIG="
set "CLEAN_BUILD="
if /I "%~2"=="--fresh" (
    set "FRESH_CONFIG=--fresh"
    set "CLEAN_BUILD=--clean-first"
)
if not defined Qt6_DIR (
    for /f "delims=" %%V in ('dir /b /ad /o-n C:\Qt 2^>nul') do (
        if not defined Qt6_DIR if exist "C:\Qt\%%V\msvc2022_64\lib\cmake\Qt6\Qt6Config.cmake" (
            set "Qt6_DIR=C:\Qt\%%V\msvc2022_64\lib\cmake\Qt6"
        )
    )
)
if not defined Qt6_DIR (
    echo Set Qt6_DIR to the Qt 6 MSVC x64 CMake package directory.
    exit /b 1
)
if not exist "%Qt6_DIR%\Qt6Config.cmake" exit /b 1
for %%I in ("%Qt6_DIR%\..\..\..") do set "QT_ROOT=%%~fI"
cmake %FRESH_CONFIG% -S "%SRC%" -B "%BUILD%" -G "Visual Studio 17 2022" -A x64 -DQt6_DIR="%Qt6_DIR%" -DCMAKE_PREFIX_PATH="%QT_ROOT%;%CMAKE_PREFIX_PATH%"
if errorlevel 1 exit /b 1
cmake --build "%BUILD%" --config "%CONFIG%" --target ibeamsim_app --parallel %CLEAN_BUILD%
if errorlevel 1 exit /b 1
set "DEPLOY=--release"
if /I "%CONFIG%"=="Debug" set "DEPLOY=--debug"
"%QT_ROOT%\bin\windeployqt.exe" %DEPLOY% "%BUILD%\%CONFIG%\iBeamSim.exe"
exit /b %errorlevel%
