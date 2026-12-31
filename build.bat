@echo off
rem Builds vkllm.exe from the C23 sources (normal Intel/AMD PCs and ARM64 / Snapdragon laptops).
rem  - Primary toolchain: LLVM Clang 19+ (auto-detected on PATH or "%ProgramFiles%\LLVM\bin",
rem    with ThinLTO + LLD + static CRT; set VKLLM_LTO=0 to disable ThinLTO)
rem  - Fallback / A/B override: GCC 14+ (set VKLLM_CC=gcc) or Visual Studio cl.exe (set VKLLM_CC=cl)
rem  - Custom output name: set OUT=vkllm-custom.exe before running build.bat
rem Nothing extra is needed for GPU support: the Vulkan driver is loaded when the program runs.
cd /d "%~dp0"
set SRC=src\main.c src\advisor.c src\vk_alloc.c src\model.c src\expert_profile.c src\model_meta.c src\package_identity.c src\loopres.c src\forecast.c src\forecast_model.c src\kernels.c src\kernels_x86.c src\kernels_arm.c src\backends\cpu\lut_cpu_ref.c src\backends\cpu\lut_cpu_x86.c src\backends\cpu\lut_cpu_arm.c src\formats\lut_cache.c src\tokenizer.c src\platform.c src\vision.c src\flashhead.c src\fh_model.c src\fh_color.c src\fh_wav.c src\fh_vae.c src\fh_wan.c src\fh_wan_attention.c src\fh_dit.c src\fh_media.c src\media_server.c src\media_worker.c src\media_request.c src\media_pcm.c src\formats\tinyasr_io.c src\operations\tinyasr_kernels.c src\models\tinyasr_vad.c src\models\tinyasr_zipformer.c src\models\tinyasr_zapformer.c src\models\tinyasr_text.c src\models\tinyasr_para.c src\models\tinyasr_lid.c src\models\tinyasr_session.c src\asr_model.c src\v5_tensors.c src\tensor_projection.c src\speech_graph.c src\gigaam.c src\omnivoice.c src\omni_codec.c src\speech_synthesis.c src\tools.c src\server.c src\auto.c src\auto_candidates.c src\auto_rank.c src\auto_tune.c src\auto\auto_lut.c src\text_pack.c src\text_cli.c src\text_plan.c src\setup.c src\model_profile.c src\nl_model.c src\nl_token.c src\nemotron_lightning.c src\diffusiongemma.c src\dg_model.c src\dg_math.c src\dg_token.c src\pull.c src\convert.c src\gpu_helper.c src\third_party\cJSON.c src\core\video_input.c src\models\decoder_layers.c src\models\loop_weights.c src\runtime\dispatch.c src\runtime\latency.c src\runtime\request.c src\runtime\text_plan_model.c src\runtime\text_runtime.c src\runtime\nl_gpu_head.c src\runtime\probe_dispatch.c src\runtime\speech.c src\runtime\speech_gpu.c src\server\speech_http.c src\cli\speech_cli.c src\runtime\video.c src\cli\video_cli.c src\cli\cvec_extract.c src\gpu_vk.c
if not defined OUT set "OUT=vkllm.exe"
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

if /i "%VKLLM_CC%"=="gcc" goto try_gcc
if /i "%VKLLM_CC%"=="cl" goto try_cl

:try_clang
set "CLANG="
for /f "delims=" %%P in ('where clang 2^>nul') do if not defined CLANG set "CLANG=%%P"
if not defined CLANG if exist "%ProgramFiles%\LLVM\bin\clang.exe" set "CLANG=%ProgramFiles%\LLVM\bin\clang.exe"
if not defined CLANG if exist "%LOCALAPPDATA%\Programs\LLVM\bin\clang.exe" set "CLANG=%LOCALAPPDATA%\Programs\LLVM\bin\clang.exe"
if defined CLANG goto build_clang
if /i "%VKLLM_CC%"=="clang" (
    echo VKLLM_CC=clang requested, but clang.exe was not found on PATH or in "%ProgramFiles%\LLVM\bin".
    exit /b 1
)
goto try_gcc

:build_clang
for %%F in ("%CLANG%") do set "CLANG_DIR=%%~dpF"
set "CLANG_TARGET="
for /f "delims=" %%T in ('"%CLANG%" -dumpmachine 2^>nul') do set "CLANG_TARGET=%%T"
set "CLANG_IS_MSVC=0"
echo %CLANG_TARGET% | findstr /i "msvc" >nul
if not errorlevel 1 set "CLANG_IS_MSVC=1"
set "CLANG_ABI=-static"
if %CLANG_IS_MSVC%==1 set "CLANG_ABI=-fms-runtime-lib=static -D_CRT_SECURE_NO_WARNINGS"
set "CLANG_LTO="
if "%VKLLM_LTO%"=="0" goto clang_lto_done
if %CLANG_IS_MSVC%==1 goto clang_check_lld_link
if exist "%CLANG_DIR%ld.lld.exe" set "CLANG_LTO=-flto=thin -fuse-ld=lld"
if defined CLANG_LTO goto clang_lto_done
where ld.lld >nul 2>nul
if not errorlevel 1 set "CLANG_LTO=-flto=thin -fuse-ld=lld"
goto clang_lto_done
:clang_check_lld_link
if exist "%CLANG_DIR%lld-link.exe" set "CLANG_LTO=-flto=thin -fuse-ld=lld"
if defined CLANG_LTO goto clang_lto_done
where lld-link >nul 2>nul
if not errorlevel 1 set "CLANG_LTO=-flto=thin -fuse-ld=lld"
:clang_lto_done
set "CLANG_CPU=-mavx2 -mfma -mf16c"
if %ARM%==1 set "CLANG_CPU=-march=armv8.2-a+dotprod"
if defined CLANG_LTO (
    echo Building with Clang ^(C23 %CLANG_LTO%^)...
) else (
    echo Building with Clang ^(C23^)...
)
"%CLANG%" -std=c23 -O3 %CLANG_CPU% %CLANG_LTO% %CLANG_ABI% -Isrc -Isrc\third_party -o "%OUT%" %SRC% -lws2_32 -ladvapi32 %MI_GCC%
goto done

:try_gcc
where gcc >nul 2>nul
if not errorlevel 1 goto build_gcc
if /i "%VKLLM_CC%"=="gcc" (
    echo VKLLM_CC=gcc requested, but gcc.exe was not found on PATH.
    exit /b 1
)
goto try_cl

:build_gcc
set "GCC_STD=-std=c23"
echo int x; | gcc -std=c23 -x c -fsyntax-only - >nul 2>&1
if errorlevel 1 set "GCC_STD=-std=c2x"
rem Avoid aligned YMM stack stores on Win64 while retaining AVX2 intrinsics.
set "WIN_MOVES="
if %ARM%==0 (
    echo int x; | gcc -mprefer-vector-width=128 -mmove-max=128 -Werror -x c -fsyntax-only - >nul 2>&1
    if not errorlevel 1 set "WIN_MOVES=-mprefer-vector-width=128 -mmove-max=128"
)
echo Building with GCC ^(%GCC_STD%^)...
if %ARM%==1 (
    gcc -O3 -march=armv8.2-a+dotprod %GCC_STD% -static -Isrc -Isrc\third_party -o "%OUT%" %SRC% -lws2_32 -ladvapi32 %MI_GCC%
) else (
    gcc -O3 -mavx2 -mfma -mf16c %WIN_MOVES% %GCC_STD% -static -Isrc -Isrc\third_party -o "%OUT%" %SRC% -lws2_32 -ladvapi32 %MI_GCC%
)
goto done

:try_cl
where cl >nul 2>nul
if errorlevel 1 goto no_cc
echo Building with Visual Studio ^(cl /std:c17^)...
if %ARM%==1 (
    cl /nologo /O2 /std:c17 /D_CRT_SECURE_NO_WARNINGS /Isrc /Isrc\third_party /Fe:%OUT% %SRC% ws2_32.lib advapi32.lib %MI_CL%
) else (
    cl /nologo /O2 /arch:AVX2 /std:c17 /D_CRT_SECURE_NO_WARNINGS /Isrc /Isrc\third_party /Fe:%OUT% %SRC% ws2_32.lib advapi32.lib %MI_CL%
)
goto done

:no_cc
echo.
echo No C compiler found. Either:
echo   - use the ready-made bin\vkllm.exe (or bin\vkllm-arm64.exe on a Snapdragon laptop), or
echo   - install LLVM Clang 19+ (winget install LLVM.LLVM) alongside Windows SDK / VS Build Tools, or
echo   - install w64devkit / MinGW-w64 GCC 14+ (https://github.com/skeeto/w64devkit) and run this from its shell.
exit /b 1

:done
if errorlevel 1 (echo Build failed & exit /b 1)
if exist "%OUT%" (echo Done: %OUT%) else (echo Build failed & exit /b 1)
