CXX ?= g++
NVCC ?= nvcc
BUILD_DIR ?= build
ARCH := $(shell uname -m)
UNAME_S := $(shell uname -s)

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
EXE_CXXFLAGS ?= -O3 $(MARCH_FLAGS) -Wall -Wextra -Werror -Iinclude
OPENMP_FLAGS ?= -fopenmp
PTHREAD_FLAGS ?= -pthread
NVCCFLAGS ?= -O3 -std=c++17 -shared -Xcompiler -fPIC -Iinclude

# Detect liburing on Linux for interrupt-driven IORING_OP_READ_FIXED direct I/O;
# on macOS compile ObjC++ Metal MTLIO with -fobjc-arc (scoped strictly to .mm) and proper Mach-O install_name.
ifeq ($(UNAME_S),Linux)
  HAS_LIBURING := $(shell test -f /usr/include/liburing.h && echo 1 || echo 0)
  ifeq ($(HAS_LIBURING),1)
    DIRECT_IO_DEFS := -DTS_HAVE_LIBURING=1
    DIRECT_IO_LIBS := -luring -lpthread -lm
  else
    DIRECT_IO_DEFS := -DTS_HAVE_LIBURING=0
    DIRECT_IO_LIBS := -lpthread -lm
  endif
  DIRECT_IO_LIB  := $(BUILD_DIR)/libts_direct_io.so
  DIRECT_IO_LINK := -shared
  DIRECT_IO_RPATH := -Wl,-rpath,'$$ORIGIN'
  DIRECT_IO_SRCS := csrc/ts_direct_io_common.cpp csrc/ts_direct_io_linux_uring.cpp csrc/tsv5_ple2_reader.cpp
  DIRECT_IO_OBJS :=
else ifeq ($(UNAME_S),Darwin)
  DIRECT_IO_DEFS :=
  DIRECT_IO_LIBS := -framework Foundation -framework Metal -lpthread -lm
  DIRECT_IO_LIB  := $(BUILD_DIR)/libts_direct_io.dylib
  INSTALL_NAME   ?= @rpath/libts_direct_io.dylib
  DIRECT_IO_LINK := -dynamiclib -install_name $(INSTALL_NAME)
  DIRECT_IO_RPATH := -Wl,-rpath,@loader_path
  DIRECT_IO_SRCS := csrc/ts_direct_io_common.cpp csrc/tsv5_ple2_reader.cpp
  DIRECT_IO_OBJS := $(BUILD_DIR)/ts_direct_io_apple_mtlio.o
else
  DIRECT_IO_DEFS :=
  DIRECT_IO_LIBS := -lpthread -lm
  DIRECT_IO_LIB  := $(BUILD_DIR)/libts_direct_io.so
  DIRECT_IO_LINK := -shared
  DIRECT_IO_RPATH := -Wl,-rpath,'$$ORIGIN'
  DIRECT_IO_SRCS := csrc/ts_direct_io_common.cpp csrc/tsv5_ple2_reader.cpp
  DIRECT_IO_OBJS :=
endif

DIRECT_IO_HDRS := include/tritspeed_common.h include/tritspeed_direct_io.h include/tritspeed_tsv5_ple2.h

CPU_LIBS := $(BUILD_DIR)/libts_decode_cpu.so $(BUILD_DIR)/libts_matmul_cpu.so $(BUILD_DIR)/libts_ssd_store.so

.PHONY: all cpu cuda direct_io test_direct_io test_direct_io_s3fifo_ple clean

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

direct_io: $(DIRECT_IO_LIB)

$(BUILD_DIR)/ts_direct_io_apple_mtlio.o: csrc/ts_direct_io_apple_mtlio.mm $(DIRECT_IO_HDRS) | $(BUILD_DIR)
	$(CXX) -std=c++17 -O3 $(MARCH_FLAGS) -fPIC -fobjc-arc -Wall -Wextra -Werror -Iinclude $(PTHREAD_FLAGS) -c $< -o $@

$(DIRECT_IO_LIB): $(DIRECT_IO_SRCS) $(DIRECT_IO_OBJS) $(DIRECT_IO_HDRS) | $(BUILD_DIR)
	$(CXX) -std=c++17 -O3 $(MARCH_FLAGS) -fPIC $(DIRECT_IO_LINK) -Wall -Wextra -Werror -Iinclude $(DIRECT_IO_DEFS) $(PTHREAD_FLAGS) $(DIRECT_IO_SRCS) $(DIRECT_IO_OBJS) -o $@ $(DIRECT_IO_LIBS)

$(BUILD_DIR)/test_direct_io_s3fifo_ple: tests/test_direct_io_s3fifo_ple.cpp $(DIRECT_IO_LIB) $(DIRECT_IO_HDRS) | $(BUILD_DIR)
	$(CXX) -std=c++17 $(EXE_CXXFLAGS) $(DIRECT_IO_DEFS) $(PTHREAD_FLAGS) tests/test_direct_io_s3fifo_ple.cpp -L$(BUILD_DIR) $(DIRECT_IO_RPATH) -lts_direct_io $(DIRECT_IO_LIBS) -o $@

test_direct_io_s3fifo_ple: $(BUILD_DIR)/test_direct_io_s3fifo_ple

test_direct_io: $(BUILD_DIR)/test_direct_io_s3fifo_ple
	./$(BUILD_DIR)/test_direct_io_s3fifo_ple

cuda: $(BUILD_DIR)/libts_decode_cuda.so

$(BUILD_DIR)/libts_decode_cuda.so: csrc/decode_cuda.cu include/tritspeed_common.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) csrc/decode_cuda.cu -o $@

clean:
	rm -rf $(BUILD_DIR)
