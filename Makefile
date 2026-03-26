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

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $(ARCH) $(OBJS) -o $(TARGET)

%.o: %.cu algorithms.h utils.h
	$(NVCC) $(NVCCFLAGS) $(ARCH) -dc $< -o $@

.PHONY: all clean

clean:
	rm -f $(TARGET) $(OBJS)
