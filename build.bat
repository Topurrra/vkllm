@echo off
rem Builds vkllm.exe from the C sources (normal Intel/AMD PCs and ARM64 / Snapdragon laptops).
rem  - With Visual Studio: open the "Native Tools Command Prompt for VS 2022" for your PC
rem    (x64, or ARM64 on a Snapdragon laptop) and run build.bat
rem  - With GCC/Clang (w64devkit, MSYS2, llvm-mingw): make sure it is on PATH and run build.bat
rem Nothing extra is needed for GPU support: the Vulkan driver is loaded when the program runs.
cd /d "%~dp0"
set SRC=src\main.c src\advisor.c src\vk_alloc.c src\model.c src\expert_profile.c src\model_meta.c src\package_identity.c src\loopres.c src\forecast.c src\forecast_model.c src\kernels.c src\kernels_x86.c src\kernels_arm.c src\tokenizer.c src\platform.c src\vision.c src\flashhead.c src\fh_model.c src\fh_color.c src\fh_wav.c src\fh_vae.c src\fh_wan.c src\fh_wan_attention.c src\fh_dit.c src\fh_media.c src\media_server.c src\media_worker.c src\media_request.c src\media_pcm.c src\speech_sherpa.c src\asr_model.c src\v5_tensors.c src\tensor_projection.c src\speech_graph.c src\gigaam.c src\omnivoice.c src\omni_codec.c src\speech_synthesis.c src\tools.c src\server.c src\auto.c src\auto_candidates.c src\auto_rank.c src\auto_tune.c src\text_pack.c src\text_cli.c src\text_plan.c src\setup.c src\model_profile.c src\nl_model.c src\nl_token.c src\nemotron_lightning.c src\diffusiongemma.c src\dg_model.c src\dg_math.c src\dg_token.c src\pull.c src\convert.c src\gpu_helper.c src\third_party\cJSON.c src\core\video_input.c src\models\decoder_layers.c src\models\loop_weights.c src\runtime\dispatch.c src\runtime\latency.c src\runtime\request.c src\runtime\text_plan_model.c src\runtime\text_runtime.c src\runtime\nl_gpu_head.c src\runtime\probe_dispatch.c src\runtime\speech.c src\runtime\speech_gpu.c src\server\speech_http.c src\cli\speech_cli.c src\runtime\video.c src\cli\video_cli.c src\gpu_vk.c
set "OUT=vkllm.exe"
set "MI_GCC="
set "MI_CL="
if defined VKLLM_MIMALLOC_DIR (
    if not exist "%VKLLM_MIMALLOC_DIR%\src\static.c" (
        echo VKLLM_MIMALLOC_DIR must point to a mimalloc source checkout.
        exit /b 1
    )
    set "OUT=vkllm-mi.exe"
    set MI_GCC=-DVKLLM_MIMALLOC=1 -UMI_MALLOC_OVERRIDE -I"%VKLLM_MIMALLOC_DIR%\include" "%VKLLM_MIMALLOC_DIR%\src\static.c" -lpsapi -lshell32 -luser32 -ladvapi32 -lbcrypt
    set MI_CL=/DVKLLM_MIMALLOC=1 /UMI_MALLOC_OVERRIDE /I"%VKLLM_MIMALLOC_DIR%\include" "%VKLLM_MIMALLOC_DIR%\src\static.c" psapi.lib shell32.lib user32.lib advapi32.lib bcrypt.lib
)
set ARM=0
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set ARM=1
if /i "%VSCMD_ARG_TGT_ARCH%"=="arm64" set ARM=1

if %ARM%==1 (
    rem On ARM64, clang makes much faster code (it uses the dot-product instructions).
    where clang >nul 2>nul
    if not errorlevel 1 (
        echo Building for ARM64 with clang...
        clang -O3 -march=armv8.2-a+dotprod -std=c11 -D_CRT_SECURE_NO_WARNINGS -Isrc -Isrc\third_party -o %OUT% %SRC% -lws2_32 -ladvapi32 %MI_GCC%
        goto done
    )
)
where cl >nul 2>nul
if %errorlevel%==0 (
    echo Building with Visual Studio ^(cl^)...
    if %ARM%==1 (
        cl /nologo /O2 /std:c11 /D_CRT_SECURE_NO_WARNINGS /Isrc /Isrc\third_party /Fe:%OUT% %SRC% ws2_32.lib advapi32.lib %MI_CL%
    ) else (
        cl /nologo /O2 /arch:AVX2 /std:c11 /D_CRT_SECURE_NO_WARNINGS /Isrc /Isrc\third_party /Fe:%OUT% %SRC% ws2_32.lib advapi32.lib %MI_CL%
    )
    goto done
)
where gcc >nul 2>nul
if errorlevel 1 goto no_gcc
rem Avoid aligned YMM stack stores on Win64 while retaining AVX2 intrinsics.
set "WIN_MOVES="
if %ARM%==0 (
    echo int x; | gcc -mprefer-vector-width=128 -mmove-max=128 -Werror -x c -fsyntax-only - >nul 2>&1
    if not errorlevel 1 set "WIN_MOVES=-mprefer-vector-width=128 -mmove-max=128"
)
echo Building with GCC...
if %ARM%==1 (
    gcc -O3 -march=armv8.2-a+dotprod -std=c11 -static -Isrc -Isrc\third_party -o %OUT% %SRC% -lws2_32 -ladvapi32 %MI_GCC%
) else (
    gcc -O3 -mavx2 -mfma -mf16c %WIN_MOVES% -std=c11 -static -Isrc -Isrc\third_party -o %OUT% %SRC% -lws2_32 -ladvapi32 %MI_GCC%
)
goto done
:no_gcc
echo.
echo No C compiler found. Either:
echo   - use the ready-made bin\vkllm.exe (or bin\vkllm-arm64.exe on a Snapdragon laptop), or
echo   - install "Build Tools for Visual Studio 2022" (C++ workload) and run this from the
echo     "Native Tools Command Prompt", or
echo   - install w64devkit (https://github.com/skeeto/w64devkit) and run this from its shell.
exit /b 1

:done
if errorlevel 1 (echo Build failed & exit /b 1)
if exist %OUT% (echo Done: %OUT%) else (echo Build failed & exit /b 1)
