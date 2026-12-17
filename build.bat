@echo off
rem Builds vkllm.exe from the C sources (normal Intel/AMD PCs and ARM64 / Snapdragon laptops).
rem  - With Visual Studio: open the "Native Tools Command Prompt for VS 2022" for your PC
rem    (x64, or ARM64 on a Snapdragon laptop) and run build.bat
rem  - With GCC/Clang (w64devkit, MSYS2, llvm-mingw): make sure it is on PATH and run build.bat
rem Nothing extra is needed for GPU support: the Vulkan driver is loaded when the program runs.
cd /d "%~dp0"
set SRC=src\main.c src\model.c src\model_meta.c src\forecast.c src\forecast_model.c src\kernels.c src\kernels_x86.c src\kernels_arm.c src\tokenizer.c src\platform.c src\vision.c src\tools.c src\server.c src\auto.c src\pull.c src\gpu_helper.c src\third_party\cJSON.c src\gpu_vk.c
set ARM=0
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set ARM=1
if /i "%VSCMD_ARG_TGT_ARCH%"=="arm64" set ARM=1

if %ARM%==1 (
    rem On ARM64, clang makes much faster code (it uses the dot-product instructions).
    where clang >nul 2>nul
    if not errorlevel 1 (
        echo Building for ARM64 with clang...
        clang -O3 -march=armv8.2-a+dotprod -std=c11 -D_CRT_SECURE_NO_WARNINGS -Isrc -Isrc\third_party -o vkllm.exe %SRC% -lws2_32
        goto done
    )
)
where cl >nul 2>nul
if %errorlevel%==0 (
    echo Building with Visual Studio ^(cl^)...
    if %ARM%==1 (
        cl /nologo /O2 /std:c11 /D_CRT_SECURE_NO_WARNINGS /Isrc /Isrc\third_party /Fe:vkllm.exe %SRC% ws2_32.lib
    ) else (
        cl /nologo /O2 /arch:AVX2 /std:c11 /D_CRT_SECURE_NO_WARNINGS /Isrc /Isrc\third_party /Fe:vkllm.exe %SRC% ws2_32.lib
    )
    goto done
)
where gcc >nul 2>nul
if %errorlevel%==0 (
    echo Building with GCC...
    if %ARM%==1 (
        gcc -O3 -march=armv8.2-a+dotprod -std=c11 -static -Isrc -Isrc\third_party -o vkllm.exe %SRC% -lws2_32
    ) else (
        gcc -O3 -mavx2 -mfma -mf16c -std=c11 -static -Isrc -Isrc\third_party -o vkllm.exe %SRC% -lws2_32
    )
    goto done
)
echo.
echo No C compiler found. Either:
echo   - use the ready-made bin\vkllm.exe (or bin\vkllm-arm64.exe on a Snapdragon laptop), or
echo   - install "Build Tools for Visual Studio 2022" (C++ workload) and run this from the
echo     "Native Tools Command Prompt", or
echo   - install w64devkit (https://github.com/skeeto/w64devkit) and run this from its shell.
exit /b 1

:done
if exist vkllm.exe (echo Done: vkllm.exe) else (echo Build failed & exit /b 1)
