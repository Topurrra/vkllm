# Linux / MinGW build (on Windows with Visual Studio, use build.bat instead)
#   make            CPU + Vulkan GPU support (the Vulkan driver is loaded at run time;
#                   without one the program simply runs on the CPU)
#   make GPU=0      CPU only
#   make shaders    rebuild src/gpu_shaders.h after editing src/shaders (needs glslangValidator)
CC ?= gcc
GPU ?= 1
ARCH := $(shell $(CC) -dumpmachine)

ifneq (,$(filter aarch64% arm64%,$(ARCH)))
  CPUFLAGS ?= -march=armv8.2-a+dotprod
else
  CPUFLAGS ?= -mavx2 -mfma -mf16c
endif
CFLAGS ?= -O3 $(CPUFLAGS) -std=c11 -Wall -Wno-unused-function
CFLAGS += -Isrc -Isrc/third_party
ifneq ($(OS),Windows_NT)
ifeq ($(shell uname -s),Darwin)
  GPU = 0
endif
endif

SRC = src/main.c src/model.c src/model_meta.c src/forecast.c src/forecast_model.c src/kernels.c src/kernels_x86.c src/kernels_arm.c src/tokenizer.c \
      src/platform.c src/vision.c src/tools.c src/server.c src/auto.c src/pull.c src/gpu_helper.c src/third_party/cJSON.c
ifeq ($(GPU),1)
  SRC += src/gpu_vk.c
else
  SRC += src/gpu_none.c
endif

ifeq ($(OS),Windows_NT)
  EXE = vkllm.exe
  LIBS = -lws2_32
else
  EXE = vkllm
  LIBS = -lm -lpthread -ldl
endif

$(EXE): $(SRC) src/*.h
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LIBS)

shaders:
	python3 tools/build_shaders.py

clean:
	rm -f vkllm vkllm.exe

.PHONY: shaders clean
