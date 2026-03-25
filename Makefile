# Compiler and Flags
NVCC = nvcc
CXXFLAGS = -O3 -Xcompiler -fopenmp
# ARCH = -gencode arch=compute_35,code=sm_35
ARCH = 

# Target executable name
TARGET = a2

# Source files
SRCS = main.cu knn.cu approx_knn.cu kmeans.cu

# Build rule
all: $(TARGET)

$(TARGET): $(SRCS)
	$(NVCC) $(CXXFLAGS) $(ARCH) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)