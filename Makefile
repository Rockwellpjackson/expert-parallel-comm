# Builds all three CUDA/NCCL dispatch backends for ctypes.
#
# On Sol, load your CUDA + NCCL modules first, then run `make`.
# If nccl.h / libnccl.so aren't on CPATH/LIBRARY_PATH, pass NCCL_HOME=/path/to/nccl.
NCCL_HOME ?=
NVCC      ?= nvcc
# A100 = sm_80 (override e.g. ARCH=sm_90 for H100)
ARCH      ?= sm_80

INC  := $(if $(NCCL_HOME),-I$(NCCL_HOME)/include,)
LIB  := $(if $(NCCL_HOME),-L$(NCCL_HOME)/lib -Xlinker -rpath -Xlinker $(NCCL_HOME)/lib,)

NVCCFLAGS := -O3 -arch=$(ARCH) -std=c++17 -Xcompiler -fPIC -shared -lineinfo

all: libfused_dispatch.so libnaive_nccl.so libnccl_dispatch.so

libfused_dispatch.so: fused_dispatch.cu dispatch_common.h
	$(NVCC) $(NVCCFLAGS) -o $@ fused_dispatch.cu

libnaive_nccl.so: naive_nccl_dispatch.cu dispatch_common.h
	$(NVCC) $(NVCCFLAGS) $(INC) -o $@ naive_nccl_dispatch.cu $(LIB) -lnccl

libnccl_dispatch.so: nccl_dispatch.cu dispatch_common.h
	$(NVCC) $(NVCCFLAGS) $(INC) -o $@ nccl_dispatch.cu $(LIB) -lnccl

clean:
	rm -f libfused_dispatch.so libnaive_nccl.so libnccl_dispatch.so

.PHONY: all clean
