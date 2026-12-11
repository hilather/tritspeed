CXX ?= g++
NVCC ?= nvcc
BUILD_DIR ?= build
ARCH := $(shell uname -m)

# On Ubuntu 24.04 (GCC 13) running on Cortex-X925/A725 (GB10), -march=native fails
# to enable dotprod/i8mm/sve2/fp16/crc32. Probe /proc/cpuinfo and set explicit -march.
ifeq ($(ARCH),aarch64)
  HAS_SVE2 := $(shell grep -qw sve2 /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
  HAS_I8MM := $(shell grep -qw i8mm /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
  HAS_DP   := $(shell grep -qw asimddp /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
  ifeq ($(HAS_SVE2)-$(HAS_I8MM),1-1)
    MARCH_FLAGS ?= -march=armv8.2-a+dotprod+i8mm+fp16+sve2+bf16+crc
  else ifeq ($(HAS_I8MM),1)
    MARCH_FLAGS ?= -march=armv8.2-a+dotprod+i8mm+fp16+bf16+crc
  else ifeq ($(HAS_DP),1)
    MARCH_FLAGS ?= -march=armv8.2-a+dotprod+fp16+crc
  else
    MARCH_FLAGS ?= -march=native
  endif
else
  MARCH_FLAGS ?= -march=native
endif

CXXFLAGS ?= -O3 $(MARCH_FLAGS) -fPIC -shared -Wall -Wextra -Werror -Iinclude
OPENMP_FLAGS ?= -fopenmp
PTHREAD_FLAGS ?= -pthread
NVCCFLAGS ?= -O3 -std=c++17 -shared -Xcompiler -fPIC -Iinclude

CPU_LIBS := $(BUILD_DIR)/libts_decode_cpu.so $(BUILD_DIR)/libts_matmul_cpu.so $(BUILD_DIR)/libts_ssd_store.so

.PHONY: all cpu cuda clean

all: cpu

cpu: $(CPU_LIBS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libts_decode_cpu.so: csrc/decode_cpu.cpp include/tritspeed_common.h | $(BUILD_DIR)
	$(CXX) -std=c++17 $(CXXFLAGS) csrc/decode_cpu.cpp -o $@ -lm

$(BUILD_DIR)/libts_matmul_cpu.so: csrc/matmul_cpu.cpp include/tritspeed_common.h | $(BUILD_DIR)
	$(CXX) -std=c++17 $(CXXFLAGS) $(OPENMP_FLAGS) csrc/matmul_cpu.cpp -o $@ -lm

$(BUILD_DIR)/libts_ssd_store.so: csrc/ssd_expert_store.cpp include/tritspeed_common.h include/tritspeed_ssd_store.h | $(BUILD_DIR)
	$(CXX) -std=c++20 $(CXXFLAGS) $(PTHREAD_FLAGS) csrc/ssd_expert_store.cpp -o $@

cuda: $(BUILD_DIR)/libts_decode_cuda.so

$(BUILD_DIR)/libts_decode_cuda.so: csrc/decode_cuda.cu include/tritspeed_common.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) csrc/decode_cuda.cu -o $@

clean:
	rm -rf $(BUILD_DIR)
