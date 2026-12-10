@echo off
setlocal enabledelayedexpansion

set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "PATH=%CUDA_PATH%\bin;%PATH%"

call "%VCVARS%" >nul 2>&1
if errorlevel 1 (
    echo Failed to initialize MSVC vcvars64.bat
    exit /b 1
)

set "ROOT=%~dp0"
set "SRC=%ROOT%src"
set "OUT=%ROOT%build"
if not exist "%OUT%" mkdir "%OUT%"

set "CL_FLAGS=/nologo /O2 /std:c++17 /EHsc /MD /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /I"%SRC%" /I"%CUDA_PATH%\include""
set "NVCC_FLAGS=-O3 -std=c++17 -gencode arch=compute_120,code=sm_120 --expt-relaxed-constexpr -Xcompiler "/O2 /MD /EHsc /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS" -I"%SRC%""
set "CUDART="%CUDA_PATH%\lib\x64\cudart.lib""

echo [1/6] Compiling kernels.cu...
nvcc %NVCC_FLAGS% -c "%SRC%\kernels.cu" -o "%OUT%\kernels.obj"
if errorlevel 1 exit /b 1

echo [2/6] Compiling core C++ units...
cl %CL_FLAGS% /c "%SRC%\gguf.cpp" /Fo"%OUT%\gguf.obj"
if errorlevel 1 exit /b 1
cl %CL_FLAGS% /c "%SRC%\tokenizer.cpp" /Fo"%OUT%\tokenizer.obj"
if errorlevel 1 exit /b 1
cl %CL_FLAGS% /c "%SRC%\model.cpp" /Fo"%OUT%\model.obj"
if errorlevel 1 exit /b 1

set "TARGET=%~1"

if "%TARGET%"=="" goto build_all
if /i "%TARGET%"=="test" goto build_test
if /i "%TARGET%"=="bench" goto build_bench
if /i "%TARGET%"=="server" goto build_server

:build_all
:build_test
if exist "%SRC%\test.cpp" (
    echo [3/6] Building qwen4-test.exe...
    cl %CL_FLAGS% /c "%SRC%\test.cpp" /Fo"%OUT%\test.obj"
    if errorlevel 1 exit /b 1
    link /nologo /OUT:"%OUT%\qwen4-test.exe" "%OUT%\test.obj" "%OUT%\model.obj" "%OUT%\gguf.obj" "%OUT%\tokenizer.obj" "%OUT%\kernels.obj" %CUDART%
    if errorlevel 1 exit /b 1
)
if /i "%TARGET%"=="test" goto done

:build_bench
if exist "%SRC%\bench.cpp" (
    echo [4/6] Building qwen4-bench.exe...
    cl %CL_FLAGS% /c "%SRC%\bench.cpp" /Fo"%OUT%\bench.obj"
    if errorlevel 1 exit /b 1
    link /nologo /OUT:"%OUT%\qwen4-bench.exe" "%OUT%\bench.obj" "%OUT%\model.obj" "%OUT%\gguf.obj" "%OUT%\tokenizer.obj" "%OUT%\kernels.obj" %CUDART%
    if errorlevel 1 exit /b 1
)
if /i "%TARGET%"=="bench" goto done

:build_server
if exist "%SRC%\server.cpp" (
    echo [5/6] Building qwen4-server.exe...
    cl %CL_FLAGS% /c "%SRC%\server.cpp" /Fo"%OUT%\server.obj"
    if errorlevel 1 exit /b 1
    link /nologo /OUT:"%OUT%\qwen4-server.exe" "%OUT%\server.obj" "%OUT%\model.obj" "%OUT%\gguf.obj" "%OUT%\tokenizer.obj" "%OUT%\kernels.obj" %CUDART% ws2_32.lib
    if errorlevel 1 exit /b 1
)

:done
echo [6/6] Build succeeded.
exit /b 0
