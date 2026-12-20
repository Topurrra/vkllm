# Linux / MinGW build (on Windows with Visual Studio, use build.bat instead)
#   make            CPU + Vulkan GPU support (the Vulkan driver is loaded at run time;
#                   without one the program simply runs on the CPU)
#   make GPU=0      CPU only
#   make shaders    rebuild src/gpu_shaders.h after editing src/shaders (needs glslangValidator)
ifeq ($(OS)-$(origin CC),Windows_NT-default)
  CC = gcc
endif
CC ?= gcc
GPU ?= 1
ARCH := $(shell $(CC) -dumpmachine)

ifneq (,$(filter aarch64% arm64%,$(ARCH)))
  CPUFLAGS ?= -march=armv8.2-a+dotprod
else
  CPUFLAGS ?= -mavx2 -mfma -mf16c
  # Win64 guarantees only 16-byte stack alignment. MinGW GCC can emit
  # aligned YMM stores to those slots. Keep explicit AVX2 kernels enabled.
  ifneq (,$(findstring mingw,$(ARCH)))
    ifneq (,$(findstring -mmove-max=,$(shell $(CC) -Q --help=target)))
      override CPUFLAGS += -mprefer-vector-width=128 -mmove-max=128
    endif
  endif
endif
CFLAGS ?= -O3 $(CPUFLAGS) -std=c11 -Wall -Wno-unused-function
CFLAGS += -Isrc -Isrc/third_party
ifneq ($(OS),Windows_NT)
ifeq ($(shell uname -s),Darwin)
  # Retain Darwin's nanosecond stat members in POSIX-enabled translation units.
  CFLAGS += -D_DARWIN_C_SOURCE
  GPU = 0
endif
endif

SRC = src/main.c src/advisor.c src/vk_alloc.c src/model.c src/model_meta.c src/package_identity.c src/loopres.c src/forecast.c src/forecast_model.c src/kernels.c src/kernels_x86.c src/kernels_arm.c src/tokenizer.c \
      src/platform.c src/vision.c src/flashhead.c src/fh_model.c src/fh_color.c src/fh_wav.c src/fh_vae.c src/fh_wan.c src/fh_wan_attention.c src/fh_dit.c src/fh_media.c src/media_server.c src/media_worker.c src/media_request.c src/media_pcm.c src/speech_sherpa.c src/asr_model.c src/v5_tensors.c src/tensor_projection.c src/speech_graph.c src/gigaam.c src/omnivoice.c src/omni_codec.c src/speech_synthesis.c src/tools.c src/server.c src/auto.c src/auto_candidates.c src/auto_rank.c src/auto_tune.c src/text_pack.c src/text_cli.c src/text_plan.c src/setup.c src/model_profile.c src/nl_model.c src/expert_profile.c src/nl_token.c src/nemotron_lightning.c src/diffusiongemma.c src/dg_model.c src/dg_math.c src/dg_token.c src/pull.c src/gpu_helper.c src/third_party/cJSON.c \
      src/core/video_input.c src/models/decoder_layers.c src/models/loop_weights.c src/runtime/dispatch.c src/runtime/latency.c src/runtime/request.c src/runtime/text_plan_model.c src/runtime/text_runtime.c src/runtime/nl_gpu_head.c src/runtime/probe_dispatch.c src/runtime/speech.c src/runtime/speech_gpu.c src/server/speech_http.c src/cli/speech_cli.c src/runtime/video.c src/cli/video_cli.c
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

$(EXE): $(SRC) src/*.h src/*.inc $(wildcard src/*/*.h src/*/public/*.h src/backends/*/public/*.h)
	$(CC) $(CFLAGS) $(MI_FLAGS) $(LDFLAGS) -o $@ $(SRC) $(MI_SRC) $(LIBS)

shaders:
	python3 tools/build_shaders.py

clean:
	rm -f vkllm vkllm.exe vkllm-mi vkllm-mi.exe

.PHONY: shaders clean
