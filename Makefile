# Linux / macOS / Windows build (on Windows, build.bat also works directly from cmd.exe)
#   make            CPU + Vulkan GPU support (the Vulkan driver is loaded at run time;
#                   without one the program simply runs on the CPU)
#   make CC=gcc     override compiler (Clang 19+ with C23 + ThinLTO is default when available)
#   make LTO=0      disable ThinLTO for faster incremental builds
#   make GPU=0      CPU only
#   make GPU=metal  Apple Silicon partial Metal backend (vkllm-metal)
#   make GPU=1      optional macOS Vulkan portability build (vkllm-vulkan)
#   make shaders    rebuild src/gpu_shaders.h after editing src/shaders (needs glslangValidator)
ifeq ($(origin CC),default)
  ifeq ($(OS),Windows_NT)
    ifneq (,$(shell where clang 2>nul))
      CC = clang
    else ifneq (,$(wildcard C:/Program?Files/LLVM/bin/clang.exe))
      CC = "C:/Program Files/LLVM/bin/clang.exe"
    else
      CC = gcc
    endif
  else
    ifneq (,$(shell command -v clang 2>/dev/null))
      CC = clang
    else
      CC = gcc
    endif
  endif
endif
CC ?= clang
ifneq ($(OS),Windows_NT)
  ifeq ($(origin CSTD),undefined)
    CSTD := $(shell printf 'int x;\n' | $(CC) -std=c23 -x c -fsyntax-only - >/dev/null 2>&1 && echo -std=c23 || echo -std=c2x)
  endif
endif
CSTD ?= -std=c23
LTO ?= 1
GPU ?= 1
ARCH := $(shell $(CC) -dumpmachine)
IS_CLANG := $(findstring clang,$(shell $(CC) --version 2>&1))

ifneq (,$(filter aarch64% arm64%,$(ARCH)))
  CPUFLAGS ?= -march=armv8.2-a+dotprod
else
  CPUFLAGS ?= -mavx2 -mfma -mf16c
  # Win64 guarantees only 16-byte stack alignment. MinGW GCC can emit
  # aligned YMM stores to those slots. Keep explicit AVX2 kernels enabled.
  ifeq (,$(IS_CLANG))
    ifneq (,$(findstring mingw,$(ARCH)))
      ifneq (,$(findstring -mmove-max=,$(shell $(CC) -Q --help=target)))
        override CPUFLAGS += -mprefer-vector-width=128 -mmove-max=128
      endif
    endif
  endif
endif
CFLAGS ?= -O3 $(CPUFLAGS) $(CSTD) -Wall -Wno-unused-function
CFLAGS += -Isrc -Isrc/third_party
ifneq ($(OS),Windows_NT)
HOST_OS := $(shell uname -s)
ifeq ($(HOST_OS),Darwin)
  # Retain Darwin's nanosecond stat members in POSIX-enabled translation units.
  CFLAGS += -D_DARWIN_C_SOURCE
  GPU = 0
endif
endif
ifneq (,$(IS_CLANG))
  ifneq (,$(findstring msvc,$(ARCH)))
    CFLAGS += -fms-runtime-lib=static -D_CRT_SECURE_NO_WARNINGS
    ifeq ($(LTO),1)
      CFLAGS += -flto=thin -fuse-ld=lld
    endif
  else ifneq (,$(or $(findstring mingw,$(ARCH)),$(findstring windows-gnu,$(ARCH))))
    LDFLAGS += -static
    ifeq ($(LTO),1)
      CFLAGS += -flto=thin -fuse-ld=lld
    endif
  else ifeq ($(HOST_OS),Darwin)
    ifeq ($(LTO),1)
      CFLAGS += -flto=thin
    endif
  else
    ifeq ($(LTO),1)
      ifneq (,$(shell command -v ld.lld 2>/dev/null))
        CFLAGS += -flto=thin -fuse-ld=lld
      endif
    endif
  endif
endif

SRC = src/main.c src/advisor.c src/vk_alloc.c src/model.c src/model_meta.c src/package_identity.c src/loopres.c src/forecast.c src/forecast_model.c src/kernels.c src/kernels_x86.c src/kernels_arm.c src/backends/cpu/lut_cpu_ref.c src/backends/cpu/lut_cpu_x86.c src/backends/cpu/lut_cpu_arm.c src/formats/lut_cache.c src/tokenizer.c \
      src/platform.c src/vision.c src/flashhead.c src/fh_model.c src/fh_color.c src/fh_wav.c src/fh_vae.c src/fh_wan.c src/fh_wan_attention.c src/fh_dit.c src/fh_media.c src/media_server.c src/media_worker.c src/media_request.c src/media_pcm.c src/formats/tinyasr_io.c src/operations/tinyasr_kernels.c src/models/tinyasr_vad.c src/models/tinyasr_zipformer.c src/models/tinyasr_zapformer.c src/models/tinyasr_text.c src/models/tinyasr_para.c src/models/tinyasr_lid.c src/models/tinyasr_session.c src/asr_model.c src/v5_tensors.c src/tensor_projection.c src/speech_graph.c src/gigaam.c src/omnivoice.c src/omni_codec.c src/speech_synthesis.c src/tools.c src/server.c src/auto.c src/auto_candidates.c src/auto_rank.c src/auto_tune.c src/auto/auto_lut.c src/text_pack.c src/text_cli.c src/text_plan.c src/setup.c src/model_profile.c src/nl_model.c src/expert_profile.c src/nl_token.c src/nemotron_lightning.c src/diffusiongemma.c src/dg_model.c src/dg_math.c src/dg_token.c src/pull.c src/convert.c src/gpu_helper.c src/third_party/cJSON.c \
      src/core/video_input.c src/models/decoder_layers.c src/models/loop_weights.c src/runtime/dispatch.c src/runtime/latency.c src/runtime/request.c src/runtime/text_plan_model.c src/runtime/text_runtime.c src/runtime/nl_gpu_head.c src/runtime/probe_dispatch.c src/runtime/speech.c src/runtime/speech_gpu.c src/server/speech_http.c src/cli/speech_cli.c src/runtime/video.c src/cli/video_cli.c src/cli/cvec_extract.c
ifeq ($(GPU),1)
  SRC += src/gpu_vk.c
else
  SRC += src/gpu_none.c
endif

ifeq ($(OS),Windows_NT)
  EXE = vkllm.exe
  LIBS = -lws2_32 -ladvapi32
else
  EXE = vkllm
  LIBS = -lm -lpthread -ldl
endif

# Optional Apple Silicon operation backend. Keep the CPU and Vulkan builds
# independent of Objective-C++ and give each Darwin variant its own binary.
ifeq ($(HOST_OS),Darwin)
  ifeq ($(GPU),metal)
    ifeq (,$(filter aarch64% arm64%,$(ARCH)))
      $(error GPU=metal requires an Apple Silicon target)
    endif
    EXE = vkllm-metal
    METAL_FLAGS = -DVKLLM_METAL
    METAL_OBJ = $(EXE).metal.o
    LIBS += -framework Foundation -framework Metal -lc++
  else ifeq ($(GPU),1)
    EXE = vkllm-vulkan
  endif
else ifeq ($(GPU),metal)
  $(error GPU=metal requires macOS)
endif

# Optional source-only allocator experiment. Keep the normal binary separate.
ifneq ($(strip $(VKLLM_MIMALLOC_DIR)),)
  EXE := $(basename $(EXE))-mi$(suffix $(EXE))
  MI_SRC = "$(VKLLM_MIMALLOC_DIR)/src/static.c"
  MI_FLAGS = -DVKLLM_MIMALLOC=1 -UMI_MALLOC_OVERRIDE -I"$(VKLLM_MIMALLOC_DIR)/include"
  ifeq ($(OS),Windows_NT)
    LIBS += -lpsapi -lshell32 -luser32 -ladvapi32 -lbcrypt
  endif
  .PHONY: $(EXE)
endif

ifneq ($(METAL_OBJ),)
$(METAL_OBJ): src/backends/metal.mm src/backends/metal_decode.inc src/backends/metal_v6.inc src/backends/metal_v7.inc src/backends/metal_delta7.inc src/backends/metal_v8.inc src/backends/metal_prefill8.inc src/backends/metal_v9.inc src/backends/metal_v10.inc src/backends/metal_v11.inc src/backends/metal_v12.inc src/backends/metal_v13.inc src/backends/metal_v14.inc src/backends/metal_v16.inc src/operations/public/attention_exp.h src/operations/public/q8_projection.h src/operations/public/delta_decode.h src/operations/public/layer_graph.h src/backends/public/apple_compute.h src/core/public/weight_layout.h src/operations/public/quant_math.h
	$(CXX) -std=c++17 -O3 -Wall -fobjc-arc -Isrc -c $< -o $@
.DEFAULT_GOAL := $(EXE)
endif

$(EXE): $(METAL_OBJ) $(SRC) src/*.h src/*.inc $(wildcard src/*/*.h src/*/public/*.h src/backends/*/public/*.h)
	$(CC) $(CFLAGS) $(METAL_FLAGS) $(MI_FLAGS) $(LDFLAGS) -o $@ $(SRC) $(MI_SRC) $(METAL_OBJ) $(LIBS)

shaders:
	python3 tools/build_shaders.py

clean:
	rm -f vkllm-metal vkllm-metal.metal.o vkllm-vulkan vkllm vkllm.exe vkllm-mi vkllm-mi.exe

.PHONY: shaders clean
