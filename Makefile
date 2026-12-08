CUDA_ARCH ?= sm_61
CXX=g++
NVCC=nvcc
CXXFLAGS=-std=c++20 -O3 -Isrc -Iinclude -pthread
NVFLAGS=-std=c++17 -O3 -x cu -DMATRIX_USE_CUDA -DMATRIX_USE_TLS -Isrc -Iinclude -Xcompiler -pthread -arch=$(CUDA_ARCH)
.PHONY: all cpu cuda test clean
all: cpu
cpu: build/matrixdb build/matrixdbd
build/matrixdb: src/main.cpp
	mkdir -p build && $(CXX) $(CXXFLAGS) src/main.cpp -o build/matrixdb
# cpu matrixdbd uses NVCC (source has unguarded CUDA calls; pure CXX fails - see http_server.hpp:2127)
build/matrixdbd: src/matrixdbd.cpp
	mkdir -p build && $(NVCC) $(NVFLAGS) -o build/matrixdbd src/matrixdbd.cpp -lcublas -lssl -lcrypto
# cuda target builds with NVCC (outputs build/matrixdbd for gate-script compat)
cuda:
	mkdir -p build && $(NVCC) $(NVFLAGS) --ptxas-options=-v -o build/matrixdbd src/matrixdbd.cpp -lcublas -lssl -lcrypto
test:
	bash scripts/run_tests.sh
clean:
	rm -rf build
