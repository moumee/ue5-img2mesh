@echo off
rem ---------------------------------------------------------------------------
rem  ReconstructionBridge - build the prebuilt CUDA extension wheels (maintainers)
rem
rem  Teammates do NOT run this. It compiles the four CUDA extensions ExMesh needs
rem  once, so setup_exmesh_env.bat can install them without CUDA Toolkit or
rem  Visual Studio Build Tools on every PC.
rem
rem  Usage:  build_exmesh_wheels.bat [cu121^|cu128]   (default: cu121)
rem
rem    cu121  RTX 20-40: Python 3.11 + torch 2.5.1+cu121 in the "exmesh" env
rem           (setup_exmesh_env.bat exmesh-src), CUDA Toolkit 12.1 (CUDA_PATH).
rem           Output: Setup\wheels\*.whl
rem    cu128  RTX 50 (Blackwell, sm_120): Python 3.11 + torch 2.7.1+cu128 in the conda
rem           env named by CU128_ENV (default rb_cu128_build). nvcc 12.8 comes from
rem           CUDA_PATH_V12_8, or from the env itself:
rem             conda install -c nvidia/label/cuda-12.8.1 cuda-nvcc cuda-cudart-dev
rem               cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev
rem               cuda-nvrtc-dev cuda-profiler-api
rem           No RTX 50 GPU is needed to build. Output: Setup\wheels\cu128\*.whl
rem
rem  Both need VS 2022 C++ Build Tools. The wheels are committed to git and
rem  setup_exmesh_env.bat installs the set that matches the GPU; update WHEELS
rem  there if the file names change. The wheels only work with the Python, torch
rem  and GPU architectures (TORCH_CUDA_ARCH_LIST) below; rebuild if these change.
rem ---------------------------------------------------------------------------
setlocal EnableExtensions

set "VARIANT=%~1"
if "%VARIANT%"=="" set "VARIANT=cu121"
set "PLUGIN_DIR=%~dp0.."
set "EXMESH=%PLUGIN_DIR%\ThirdParty\ExMesh"
set "NVDIFFRAST_REF=v0.4.0"
set "PYTORCH3D_REF=v0.7.9"
set "FORCE_CUDA=1"
set "DISTUTILS_USE_SDK=1"

if /I "%VARIANT%"=="cu121" goto :variant_cu121
if /I "%VARIANT%"=="cu128" goto :variant_cu128
echo [ERROR] unknown variant "%VARIANT%". Use cu121 or cu128.
exit /b 1

:variant_cu121
set "ENV_NAME=exmesh"
set "OUT=%~dp0wheels"
rem RTX 20 (7.5), A100 (8.0), RTX 30 (8.6), RTX 40 (8.9), H100 (9.0) + PTX for newer.
set "TORCH_CUDA_ARCH_LIST=7.5;8.0;8.6;8.9;9.0+PTX"
set "TOOLKIT=%CUDA_PATH%"
rem nvcc 12.1 only accepts MSVC up to 14.39
set "MSVC_PREFS=14.39"
goto :variant_done

:variant_cu128
set "ENV_NAME=rb_cu128_build"
if defined CU128_ENV set "ENV_NAME=%CU128_ENV%"
set "OUT=%~dp0wheels\cu128"
rem RTX 50 (12.0) + PTX for newer.
set "TORCH_CUDA_ARCH_LIST=12.0+PTX"
set "TOOLKIT=%CUDA_PATH_V12_8%"
set "MSVC_PREFS=14.39 14.38 14.44"
goto :variant_done

:variant_done
rem Maintainer test builds, e.g. the cu128 wheels for the local GPU in a scratch folder:
rem   set RB_WHEEL_ARCHS=8.9 & set RB_WHEEL_OUT=%TEMP%\wheels_test & build_exmesh_wheels.bat cu128
if defined RB_WHEEL_ARCHS set "TORCH_CUDA_ARCH_LIST=%RB_WHEEL_ARCHS%"
if defined RB_WHEEL_OUT set "OUT=%RB_WHEEL_OUT%"
set "CONDA="
for %%D in (
    "%USERPROFILE%\miniconda3"
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\miniforge3"
    "%LOCALAPPDATA%\miniconda3"
    "C:\ProgramData\miniconda3"
    "C:\ProgramData\anaconda3"
) do if not defined CONDA if exist "%%~D\condabin\conda.bat" set "CONDA=%%~D\condabin\conda.bat"
if not defined CONDA (
    echo [ERROR] conda not found.
    exit /b 1
)

rem No system CUDA Toolkit for this variant: use nvcc from the conda env (Library\bin).
for %%C in ("%CONDA%") do set "CONDA_ROOT=%%~dpC.."
if not defined TOOLKIT set "TOOLKIT=%CONDA_ROOT%\envs\%ENV_NAME%\Library"
if not exist "%TOOLKIT%\bin\nvcc.exe" (
    echo [ERROR] nvcc not found in "%TOOLKIT%\bin". Install the CUDA Toolkit for %VARIANT% first.
    exit /b 1
)
set "CUDA_HOME=%TOOLKIT%"
set "CUDA_PATH=%TOOLKIT%"

rem Compile inside a VS 2022 developer environment so cl.exe / link.exe are found.
rem Prefer the MSVC toolsets in MSVC_PREFS: nvcc rejects toolsets newer than it knows.
set "VCVARS="
set "VCVER="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq delims=" %%I in (`"%VSWHERE%" -all -products * -version [17.0^,18.0^) -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" (
            if not defined VCVARS set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
            for %%V in (%MSVC_PREFS%) do for /d %%T in ("%%I\VC\Tools\MSVC\%%V*") do if not defined VCVER (
                set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
                set "VCVER=%%V"
            )
        )
    )
)
if not defined VCVARS (
    echo [ERROR] Visual Studio 2022 C++ Build Tools not found.
    exit /b 1
)
if defined VCVER (
    call "%VCVARS%" -vcvars_ver=%VCVER% >nul || goto :fail
) else (
    echo [WARN] MSVC %MSVC_PREFS% toolset not found; using the default VS 2022 toolset.
    call "%VCVARS%" >nul || goto :fail
    set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
)
rem After vcvars (which rewrites PATH/LIB): nvcc first; conda keeps the CUDA import
rem libraries in Library\lib instead of lib\x64.
set "PATH=%TOOLKIT%\bin;%PATH%"
if exist "%TOOLKIT%\lib\cudart.lib" set "LIB=%TOOLKIT%\lib;%LIB%"
rem ...and the CCCL headers (nv/target, cuda/std) in include\targets\x64, which nvcc finds
rem but cl.exe (the .cpp files that include cuda_fp16.h) does not.
if exist "%TOOLKIT%\include\targets\x64\nv" set "INCLUDE=%TOOLKIT%\include\targets\x64;%INCLUDE%"
echo Variant %VARIANT%: env %ENV_NAME%, CUDA %TOOLKIT%, archs %TORCH_CUDA_ARCH_LIST%, MSVC %VCVER%
where cl.exe
where nvcc.exe

if not exist "%OUT%" mkdir "%OUT%"
rem The cu128 env gets conda's VS2017 compiler activation with the CUDA packages, which
rem breaks the VS 2022 environment above: run its python without activating the env.
set PY=call "%CONDA%" run -n %ENV_NAME% --no-capture-output python
if /I "%VARIANT%"=="cu128" set PY="%CONDA_ROOT%\envs\%ENV_NAME%\python.exe"
set WHEEL=%PY% -m pip wheel --no-deps --no-build-isolation -w "%OUT%"

%PY% -m pip install wheel setuptools ninja || goto :fail
%WHEEL% "%EXMESH%\PGSR\submodules\simple-knn" || goto :fail
%WHEEL% "%EXMESH%\PGSR\submodules\diff-plane-rasterization" || goto :fail
%WHEEL% "git+https://github.com/NVlabs/nvdiffrast.git@%NVDIFFRAST_REF%" || goto :fail
%WHEEL% "git+https://github.com/facebookresearch/pytorch3d.git@%PYTORCH3D_REF%" || goto :fail

echo.
echo Wheels written to %OUT%:
dir /b "%OUT%\*.whl"
exit /b 0

:fail
echo.
echo [ERROR] Wheel build failed. See the messages above.
exit /b 1
