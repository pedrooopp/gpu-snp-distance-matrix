# Build the three CUDA programs into ./bin
#   make            -> all three
#   make ARCH=sm_80 -> target another GPU (the int4 WMMA path needs sm_75 or newer)
NVCC ?= nvcc
ARCH ?= sm_75
NVCCFLAGS ?= -O3 -arch=$(ARCH)
LIBS := -lcublas

TARGETS := bin/snp_bits bin/snp_tensor_cores bin/cublas_baseline

.PHONY: all clean
all: $(TARGETS)

bin/%: src/%.cu | bin
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LIBS)

bin:
	mkdir -p bin

clean:
	rm -rf bin *.nsys-rep *.sqlite
