#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include "utils.h"

void run_kmeans(int n, int k, int T, const std::vector<Point>& points) {
    // 1. cudaMalloc for points and results
    // 2. cudaMemcpy to Device
    // 3. Launch knn_kernel
    // 4. cudaMemcpy to Host
    // 5. Write to knn.txt in format x&y&z&I' [cite: 76]
}