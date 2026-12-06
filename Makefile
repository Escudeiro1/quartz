# Quartz build. Machine-specific settings (CUDA path, host compiler, default model) go in local.mk,
# which is not in git: copy local.mk.example and edit it.
-include local.mk

CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
HOSTCXX   ?= g++
CUDALIB   ?= $(CUDA_HOME)/targets/x86_64-linux/lib
# RTX 50 series (sm_120) + RTX 30 series (sm_86). Add your own if you are brave.
ARCH      ?= -gencode arch=compute_120,code=sm_120 -gencode arch=compute_86,code=sm_86
FLAGS      = -O3 -std=c++20 -ccbin $(HOSTCXX) $(ARCH) -lineinfo $(EXTRA_FLAGS)
ifneq ($(QUARTZ_DEFAULT_MODEL),)
FLAGS     += -DQUARTZ_DEFAULT_MODEL='"$(QUARTZ_DEFAULT_MODEL)"'
endif
LIBS       = -Xlinker -rpath,$(CUDALIB)

build/quartz: engine/*.cu engine/*.cuh engine/*.h
	@mkdir -p build
	$(NVCC) $(FLAGS) engine/main.cu -o $@ $(LIBS)

clean:
	rm -f build/quartz

.PHONY: clean
