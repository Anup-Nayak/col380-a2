#include <cuda_runtime.h>

#include <chrono>
#include <iostream>
#include <fstream>
#include <vector>

#include "algorithms.h"

namespace {

constexpr int kBlockSize = 128;
constexpr int kMaxKnnNeighbors = 256;

#ifdef A2_ENABLE_DEBUG_METRICS

struct ScopedCudaTimer {
    cudaEvent_t start;
    cudaEvent_t stop;
    float* outputMs;

    explicit ScopedCudaTimer(float* output) : outputMs(output) {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
    }

    ~ScopedCudaTimer() {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(outputMs, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
};

void printActiveDeviceInfo() {
    int device = 0;
    cudaGetDevice(&device);

    cudaDeviceProp props{};
    cudaGetDeviceProperties(&props, device);

    std::cout << "[knn] GPU device: " << device
              << " (" << props.name << ")\n";
    std::cout << "[knn] SMs: " << props.multiProcessorCount
              << ", sharedMemPerBlock: " << props.sharedMemPerBlock
              << ", maxThreadsPerBlock: " << props.maxThreadsPerBlock << '\n';
}

#endif

__device__ inline bool isLexSmallerByIndex(
    int lhsIdx,
    int rhsIdx,
    const int* pointX,
    const int* pointY,
    const int* pointZ
) {
    if (pointX[lhsIdx] != pointX[rhsIdx]) return pointX[lhsIdx] < pointX[rhsIdx];
    if (pointY[lhsIdx] != pointY[rhsIdx]) return pointY[lhsIdx] < pointY[rhsIdx];
    return pointZ[lhsIdx] < pointZ[rhsIdx];
}

__device__ inline bool isWorseCandidate(
    long long lhsDistance,
    int lhsIdx,
    long long rhsDistance,
    int rhsIdx,
    const int* pointX,
    const int* pointY,
    const int* pointZ
) {
    if (lhsDistance != rhsDistance) {
        return lhsDistance > rhsDistance;
    }
    return isLexSmallerByIndex(rhsIdx, lhsIdx, pointX, pointY, pointZ);
}

__device__ inline bool isBetterCandidate(
    long long lhsDistance,
    int lhsIdx,
    long long rhsDistance,
    int rhsIdx,
    const int* pointX,
    const int* pointY,
    const int* pointZ
) {
    if (lhsDistance != rhsDistance) {
        return lhsDistance < rhsDistance;
    }
    return isLexSmallerByIndex(lhsIdx, rhsIdx, pointX, pointY, pointZ);
}

__device__ inline void swapHeapEntries(
    long long* heapDistances,
    int* heapIndices,
    int a,
    int b
) {
    const long long tmpDistance = heapDistances[a];
    heapDistances[a] = heapDistances[b];
    heapDistances[b] = tmpDistance;

    const int tmpIndex = heapIndices[a];
    heapIndices[a] = heapIndices[b];
    heapIndices[b] = tmpIndex;
}

__device__ inline void siftUpHeap(
    long long* heapDistances,
    int* heapIndices,
    int pos,
    const int* pointX,
    const int* pointY,
    const int* pointZ
) {
    while (pos > 0) {
        const int parent = (pos - 1) / 2;
        if (!isWorseCandidate(
                heapDistances[pos], heapIndices[pos],
                heapDistances[parent], heapIndices[parent],
                pointX, pointY, pointZ)) {
            break;
        }
        swapHeapEntries(heapDistances, heapIndices, pos, parent);
        pos = parent;
    }
}

__device__ inline void siftDownHeap(
    long long* heapDistances,
    int* heapIndices,
    int size,
    int pos,
    const int* pointX,
    const int* pointY,
    const int* pointZ
) {
    while (true) {
        const int left = pos * 2 + 1;
        const int right = left + 1;
        int worst = pos;

        if (left < size &&
            isWorseCandidate(
                heapDistances[left], heapIndices[left],
                heapDistances[worst], heapIndices[worst],
                pointX, pointY, pointZ)) {
            worst = left;
        }

        if (right < size &&
            isWorseCandidate(
                heapDistances[right], heapIndices[right],
                heapDistances[worst], heapIndices[worst],
                pointX, pointY, pointZ)) {
            worst = right;
        }

        if (worst == pos) {
            break;
        }

        swapHeapEntries(heapDistances, heapIndices, pos, worst);
        pos = worst;
    }
}

__global__ void knnKernel(
    int n,
    int neighborCount,
    const int* pointX,
    const int* pointY,
    const int* pointZ,
    const int* intensities,
    int* outputIntensities
) {
    __shared__ int tileX[kBlockSize];
    __shared__ int tileY[kBlockSize];
    __shared__ int tileZ[kBlockSize];
    __shared__ int tileIndex[kBlockSize];

    const int queryIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool isActive = queryIdx < n;

    long long heapDistances[kMaxKnnNeighbors];
    int heapIndices[kMaxKnnNeighbors];
    int heapSize = 0;

    const int qx = isActive ? pointX[queryIdx] : 0;
    const int qy = isActive ? pointY[queryIdx] : 0;
    const int qz = isActive ? pointZ[queryIdx] : 0;

    for (int tileStart = 0; tileStart < n; tileStart += blockDim.x) {
        const int candidateIdx = tileStart + threadIdx.x;
        if (candidateIdx < n) {
            tileX[threadIdx.x] = pointX[candidateIdx];
            tileY[threadIdx.x] = pointY[candidateIdx];
            tileZ[threadIdx.x] = pointZ[candidateIdx];
            tileIndex[threadIdx.x] = candidateIdx;
        }
        __syncthreads();

        const int tileSize = min(blockDim.x, n - tileStart);
        for (int localIdx = 0; localIdx < tileSize; ++localIdx) {
            if (isActive) {
                const long long dx = static_cast<long long>(qx) - static_cast<long long>(tileX[localIdx]);
                const long long dy = static_cast<long long>(qy) - static_cast<long long>(tileY[localIdx]);
                const long long dz = static_cast<long long>(qz) - static_cast<long long>(tileZ[localIdx]);
                const long long distance = dx * dx + dy * dy + dz * dz;
                const int globalIdx = tileIndex[localIdx];

                if (heapSize < neighborCount) {
                    heapDistances[heapSize] = distance;
                    heapIndices[heapSize] = globalIdx;
                    siftUpHeap(heapDistances, heapIndices, heapSize, pointX, pointY, pointZ);
                    ++heapSize;
                } else if (isBetterCandidate(
                               distance, globalIdx,
                               heapDistances[0], heapIndices[0],
                               pointX, pointY, pointZ)) {
                    heapDistances[0] = distance;
                    heapIndices[0] = globalIdx;
                    siftDownHeap(heapDistances, heapIndices, heapSize, 0, pointX, pointY, pointZ);
                }
            }
        }

        __syncthreads();
    }

    if (!isActive) {
        return;
    }

    int histogram[256];
    #pragma unroll
    for (int value = 0; value < 256; ++value) {
        histogram[value] = 0;
    }

    for (int idx = 0; idx < heapSize; ++idx) {
        ++histogram[intensities[heapIndices[idx]]];
    }

    const int originalIntensity = intensities[queryIdx];
    int cdfAtIntensity = 0;
    int cMin = 0;
    for (int value = 0; value <= originalIntensity; ++value) {
        cdfAtIntensity += histogram[value];
        if (cMin == 0 && cdfAtIntensity > 0) {
            cMin = cdfAtIntensity;
        }
    }

    outputIntensities[queryIdx] = remapIntensityFromCdf(
        originalIntensity,
        cdfAtIntensity,
        cMin,
        neighborCount
    );
}

void writeKnnOutput(const std::vector<Point>& points, const std::vector<int>& outputIntensities) {
    std::ofstream out("knn.txt");
    for (size_t i = 0; i < points.size(); ++i) {
        out << points[i].x << ' '
            << points[i].y << ' '
            << points[i].z << ' '
            << outputIntensities[i] << '\n';
    }
}

}  // namespace

void run_knn(int n, int k, const std::vector<Point>& points) {
#ifdef A2_ENABLE_DEBUG_METRICS
    printActiveDeviceInfo();
    const auto cpuStart = std::chrono::steady_clock::now();
#endif

    const int neighborCount = k + 1;

    std::vector<int> hostPointX(n);
    std::vector<int> hostPointY(n);
    std::vector<int> hostPointZ(n);
    std::vector<int> hostIntensity(n);
    std::vector<int> hostOutputIntensities(n);

    for (int i = 0; i < n; ++i) {
        hostPointX[i] = points[i].x;
        hostPointY[i] = points[i].y;
        hostPointZ[i] = points[i].z;
        hostIntensity[i] = points[i].intensity;
    }

    int* dPointX = nullptr;
    int* dPointY = nullptr;
    int* dPointZ = nullptr;
    int* dIntensity = nullptr;
    int* dOutputIntensities = nullptr;

#ifdef A2_ENABLE_DEBUG_METRICS
    float h2dMs = 0.0f;
    float kernelMs = 0.0f;
    float d2hMs = 0.0f;
#endif

    cudaMalloc(&dPointX, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dPointY, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dPointZ, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dIntensity, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dOutputIntensities, static_cast<size_t>(n) * sizeof(int));

    {
#ifdef A2_ENABLE_DEBUG_METRICS
        ScopedCudaTimer timer(&h2dMs);
#endif
        cudaMemcpy(dPointX, hostPointX.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dPointY, hostPointY.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dPointZ, hostPointZ.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dIntensity, hostIntensity.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
    }

    const int gridSize = (n + kBlockSize - 1) / kBlockSize;
    {
#ifdef A2_ENABLE_DEBUG_METRICS
        ScopedCudaTimer timer(&kernelMs);
#endif
        knnKernel<<<gridSize, kBlockSize>>>(
            n,
            neighborCount,
            dPointX,
            dPointY,
            dPointZ,
            dIntensity,
            dOutputIntensities
        );
    }

    {
#ifdef A2_ENABLE_DEBUG_METRICS
        ScopedCudaTimer timer(&d2hMs);
#endif
        cudaMemcpy(
            hostOutputIntensities.data(),
            dOutputIntensities,
            static_cast<size_t>(n) * sizeof(int),
            cudaMemcpyDeviceToHost
        );
    }

    writeKnnOutput(points, hostOutputIntensities);

    cudaFree(dPointX);
    cudaFree(dPointY);
    cudaFree(dPointZ);
    cudaFree(dIntensity);
    cudaFree(dOutputIntensities);

#ifdef A2_ENABLE_DEBUG_METRICS
    const auto cpuEnd = std::chrono::steady_clock::now();
    const double totalMs =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
    std::cout << "[knn] n=" << n << ", k=" << k << ", neighborhood=" << neighborCount << '\n';
    std::cout << "[knn] h2d ms: " << h2dMs << '\n';
    std::cout << "[knn] kernel ms: " << kernelMs << '\n';
    std::cout << "[knn] d2h ms: " << d2hMs << '\n';
    std::cout << "[knn] total measured gpu path ms: " << (h2dMs + kernelMs + d2hMs) << '\n';
    std::cout << "[knn] total wall-clock ms: " << totalMs << '\n';
#endif
}
