# Compiler and Flags
NVCC = nvcc
NVCCFLAGS = -O3 -Xcompiler -fopenmp
DEBUG_METRICS ?= 0
ifeq ($(DEBUG_METRICS),1)
NVCCFLAGS += -DA2_ENABLE_DEBUG_METRICS
endif
# ARCH = -gencode arch=compute_35,code=sm_35
ARCH = 
TARGET = a2
SRCS = main.cu knn.cu approx_knn.cu kmeans.cu
OBJS = $(SRCS:.cu=.o)
INPUT ?= input.txt

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $(ARCH) $(OBJS) -o $(TARGET)

%.o: %.cu algorithms.h utils.h
	$(NVCC) $(NVCCFLAGS) $(ARCH) -dc $< -o $@

.PHONY: all clean

.PHONY: compare_knn

compare_knn: $(TARGET)
	@echo "== exact knn =="
	@./$(TARGET) $(INPUT) knn | tee knn_debug.log
	@echo "== approx knn =="
	@./$(TARGET) $(INPUT) approx_knn | tee approx_knn_debug.log
	@python3 -c 'from pathlib import Path; import re; text1 = Path("knn_debug.log").read_text(); text2 = Path("approx_knn_debug.log").read_text(); m1 = re.search(r"\[knn\] total wall-clock ms: ([0-9]+(?:\.[0-9]+)?)", text1); m2 = re.search(r"\[approx_knn\] total wall-clock ms: ([0-9]+(?:\.[0-9]+)?)", text2); assert m1 and m2, "Build with DEBUG_METRICS=1."; knn_ms = float(m1.group(1)); approx_ms = float(m2.group(1)); print(f"exact knn wall-clock ms   : {knn_ms:.3f}"); print(f"approx knn wall-clock ms  : {approx_ms:.3f}"); print(f"speedup (knn/approx)      : {(knn_ms / approx_ms):.3f}x" if approx_ms > 0.0 else "speedup (knn/approx)      : inf")'

clean:
	rm -f $(TARGET) $(OBJS)
