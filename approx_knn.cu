#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <limits>
#include <vector>

#include "algorithms.h"

namespace {

constexpr int kBlockSize = 128;
constexpr int kMaxApproxNeighbors = 256;

// Tuning knobs for approx-KNN.
constexpr double kCellSizeMultiplier = 1.00;
constexpr int kMaxSearchRadius = 3;
constexpr int kMinCandidateMultiplier = 16;
constexpr int kMaxCandidatesPerQuery = 16384;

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

    std::cout << "[approx_knn] GPU device: " << device
              << " (" << props.name << ")\n";
    std::cout << "[approx_knn] SMs: " << props.multiProcessorCount
              << ", sharedMemPerBlock: " << props.sharedMemPerBlock
              << ", maxThreadsPerBlock: " << props.maxThreadsPerBlock << '\n';
}

#endif

struct GridEntry {
    unsigned long long key;
    int originalIndex;
};

__host__ __device__ inline unsigned long long encodeCellKey(int cx, int cy, int cz) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(cx)) << 42) |
           (static_cast<unsigned long long>(static_cast<unsigned int>(cy)) << 21) |
           static_cast<unsigned long long>(static_cast<unsigned int>(cz));
}

__device__ inline bool isLexSmallerByOriginalIndex(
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
    return isLexSmallerByOriginalIndex(rhsIdx, lhsIdx, pointX, pointY, pointZ);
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
    return isLexSmallerByOriginalIndex(lhsIdx, rhsIdx, pointX, pointY, pointZ);
}

__device__ inline void swapHeapEntries(long long* heapDistances, int* heapIndices, int a, int b) {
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

__device__ inline int findCellRange(
    unsigned long long key,
    int numCells,
    const unsigned long long* uniqueCellKeys
) {
    int low = 0;
    int high = numCells - 1;

    while (low <= high) {
        const int mid = low + (high - low) / 2;
        const unsigned long long midKey = uniqueCellKeys[mid];
        if (midKey == key) {
            return mid;
        }
        if (midKey < key) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    return -1;
}

__global__ void approxKnnKernel(
    int n,
    int neighborCount,
    int numCells,
    int minX,
    int minY,
    int minZ,
    int cellSize,
    int minCandidateCount,
    int maxCandidatesPerQuery,
    const int* originalPointX,
    const int* originalPointY,
    const int* originalPointZ,
    const int* originalIntensities,
    const int* sortedOriginalIndices,
    const int* sortedPointX,
    const int* sortedPointY,
    const int* sortedPointZ,
    const unsigned long long* uniqueCellKeys,
    const int* cellStarts,
    const int* cellEnds,
    int* outputIntensities
) {
    const int queryIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (queryIdx >= n) {
        return;
    }

    long long heapDistances[kMaxApproxNeighbors];
    int heapIndices[kMaxApproxNeighbors];
    int heapSize = 0;
    int candidateCount = 0;

    const int qx = originalPointX[queryIdx];
    const int qy = originalPointY[queryIdx];
    const int qz = originalPointZ[queryIdx];

    const int baseCellX = (qx - minX) / cellSize;
    const int baseCellY = (qy - minY) / cellSize;
    const int baseCellZ = (qz - minZ) / cellSize;

    for (int radius = 0; radius <= kMaxSearchRadius; ++radius) {
        for (int dx = -radius; dx <= radius; ++dx) {
            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dz = -radius; dz <= radius; ++dz) {
                    if (radius > 0 &&
                        max(max(abs(dx), abs(dy)), abs(dz)) != radius) {
                        continue;
                    }

                    const int cellX = baseCellX + dx;
                    const int cellY = baseCellY + dy;
                    const int cellZ = baseCellZ + dz;
                    if (cellX < 0 || cellY < 0 || cellZ < 0) {
                        continue;
                    }

                    const unsigned long long cellKey = encodeCellKey(cellX, cellY, cellZ);
                    const int cellPos = findCellRange(cellKey, numCells, uniqueCellKeys);
                    if (cellPos < 0) {
                        continue;
                    }

                    const int start = cellStarts[cellPos];
                    const int end = cellEnds[cellPos];
                    for (int sortedIdx = start; sortedIdx < end; ++sortedIdx) {
                        const int candidateOriginalIdx = sortedOriginalIndices[sortedIdx];
                        const long long dx64 =
                            static_cast<long long>(qx) - static_cast<long long>(sortedPointX[sortedIdx]);
                        const long long dy64 =
                            static_cast<long long>(qy) - static_cast<long long>(sortedPointY[sortedIdx]);
                        const long long dz64 =
                            static_cast<long long>(qz) - static_cast<long long>(sortedPointZ[sortedIdx]);
                        const long long distance = dx64 * dx64 + dy64 * dy64 + dz64 * dz64;

                        ++candidateCount;
                        if (heapSize < neighborCount) {
                            heapDistances[heapSize] = distance;
                            heapIndices[heapSize] = candidateOriginalIdx;
                            siftUpHeap(
                                heapDistances,
                                heapIndices,
                                heapSize,
                                originalPointX,
                                originalPointY,
                                originalPointZ
                            );
                            ++heapSize;
                        } else if (isBetterCandidate(
                                       distance,
                                       candidateOriginalIdx,
                                       heapDistances[0],
                                       heapIndices[0],
                                       originalPointX,
                                       originalPointY,
                                       originalPointZ)) {
                            heapDistances[0] = distance;
                            heapIndices[0] = candidateOriginalIdx;
                            siftDownHeap(
                                heapDistances,
                                heapIndices,
                                heapSize,
                                0,
                                originalPointX,
                                originalPointY,
                                originalPointZ
                            );
                        }

                        if (candidateCount >= maxCandidatesPerQuery) {
                            break;
                        }
                    }

                    if (candidateCount >= maxCandidatesPerQuery) {
                        break;
                    }
                }
                if (candidateCount >= maxCandidatesPerQuery) {
                    break;
                }
            }
            if (candidateCount >= maxCandidatesPerQuery) {
                break;
            }
        }

        if (candidateCount >= minCandidateCount || candidateCount >= maxCandidatesPerQuery) {
            break;
        }
    }

    int histogram[256];
    #pragma unroll
    for (int value = 0; value < 256; ++value) {
        histogram[value] = 0;
    }

    for (int idx = 0; idx < heapSize; ++idx) {
        ++histogram[originalIntensities[heapIndices[idx]]];
    }

    const int originalIntensity = originalIntensities[queryIdx];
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

void writeApproxOutput(const std::vector<Point>& points, const std::vector<int>& outputIntensities) {
    std::ofstream out("approx_knn.txt");
    for (size_t i = 0; i < points.size(); ++i) {
        out << points[i].x << ' '
            << points[i].y << ' '
            << points[i].z << ' '
            << outputIntensities[i] << '\n';
    }
}

}  // namespace

void run_approx_knn(int n, int k, const std::vector<Point>& points) {
#ifdef A2_ENABLE_DEBUG_METRICS
    printActiveDeviceInfo();
    const auto cpuStart = std::chrono::steady_clock::now();
    const auto preprocessStart = std::chrono::steady_clock::now();
#endif

    const int neighborCount = k + 1;
    if (neighborCount > kMaxApproxNeighbors) {
        return;
    }

    int minX = points[0].x;
    int maxX = points[0].x;
    int minY = points[0].y;
    int maxY = points[0].y;
    int minZ = points[0].z;
    int maxZ = points[0].z;

    std::vector<int> hostPointX(n);
    std::vector<int> hostPointY(n);
    std::vector<int> hostPointZ(n);
    std::vector<int> hostIntensity(n);

    for (int i = 0; i < n; ++i) {
        hostPointX[i] = points[i].x;
        hostPointY[i] = points[i].y;
        hostPointZ[i] = points[i].z;
        hostIntensity[i] = points[i].intensity;

        minX = std::min(minX, points[i].x);
        maxX = std::max(maxX, points[i].x);
        minY = std::min(minY, points[i].y);
        maxY = std::max(maxY, points[i].y);
        minZ = std::min(minZ, points[i].z);
        maxZ = std::max(maxZ, points[i].z);
    }

    const long long rangeX = static_cast<long long>(maxX) - static_cast<long long>(minX) + 1LL;
    const long long rangeY = static_cast<long long>(maxY) - static_cast<long long>(minY) + 1LL;
    const long long rangeZ = static_cast<long long>(maxZ) - static_cast<long long>(minZ) + 1LL;
    const double volume = static_cast<double>(rangeX) * static_cast<double>(rangeY) * static_cast<double>(rangeZ);
    const double expectedPointsPerCell =
        std::max(static_cast<double>(neighborCount * kMinCandidateMultiplier), 8.0);
    const double idealCellSize =
        std::cbrt((volume * expectedPointsPerCell) / static_cast<double>(n));
    const int cellSize = std::max(1, static_cast<int>(std::floor(idealCellSize * kCellSizeMultiplier)));

    std::vector<GridEntry> entries(n);
    for (int i = 0; i < n; ++i) {
        const int cellX = (points[i].x - minX) / cellSize;
        const int cellY = (points[i].y - minY) / cellSize;
        const int cellZ = (points[i].z - minZ) / cellSize;
        entries[i] = {encodeCellKey(cellX, cellY, cellZ), i};
    }

    std::sort(entries.begin(), entries.end(), [](const GridEntry& a, const GridEntry& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.originalIndex < b.originalIndex;
    });

    std::vector<int> sortedOriginalIndices(n);
    std::vector<int> sortedPointX(n);
    std::vector<int> sortedPointY(n);
    std::vector<int> sortedPointZ(n);
    std::vector<unsigned long long> uniqueCellKeys;
    std::vector<int> cellStarts;
    std::vector<int> cellEnds;

    for (int i = 0; i < n; ++i) {
        const int originalIdx = entries[i].originalIndex;
        sortedOriginalIndices[i] = originalIdx;
        sortedPointX[i] = points[originalIdx].x;
        sortedPointY[i] = points[originalIdx].y;
        sortedPointZ[i] = points[originalIdx].z;

        if (i == 0 || entries[i].key != entries[i - 1].key) {
            uniqueCellKeys.push_back(entries[i].key);
            cellStarts.push_back(i);
            if (!cellEnds.empty()) {
                cellEnds.back() = i;
            }
            cellEnds.push_back(n);
        }
    }

    const int numCells = static_cast<int>(uniqueCellKeys.size());
    const int minCandidateCount = std::min(n, neighborCount * kMinCandidateMultiplier);

#ifdef A2_ENABLE_DEBUG_METRICS
    const auto preprocessEnd = std::chrono::steady_clock::now();
    const double preprocessMs =
        std::chrono::duration<double, std::milli>(preprocessEnd - preprocessStart).count();
    float h2dMs = 0.0f;
    float kernelMs = 0.0f;
    float d2hMs = 0.0f;
#endif

    int* dOriginalPointX = nullptr;
    int* dOriginalPointY = nullptr;
    int* dOriginalPointZ = nullptr;
    int* dOriginalIntensity = nullptr;
    int* dSortedOriginalIndices = nullptr;
    int* dSortedPointX = nullptr;
    int* dSortedPointY = nullptr;
    int* dSortedPointZ = nullptr;
    int* dCellStarts = nullptr;
    int* dCellEnds = nullptr;
    int* dOutputIntensities = nullptr;
    unsigned long long* dUniqueCellKeys = nullptr;

    cudaMalloc(&dOriginalPointX, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dOriginalPointY, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dOriginalPointZ, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dOriginalIntensity, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dSortedOriginalIndices, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dSortedPointX, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dSortedPointY, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dSortedPointZ, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dUniqueCellKeys, static_cast<size_t>(numCells) * sizeof(unsigned long long));
    cudaMalloc(&dCellStarts, static_cast<size_t>(numCells) * sizeof(int));
    cudaMalloc(&dCellEnds, static_cast<size_t>(numCells) * sizeof(int));
    cudaMalloc(&dOutputIntensities, static_cast<size_t>(n) * sizeof(int));

    {
#ifdef A2_ENABLE_DEBUG_METRICS
        ScopedCudaTimer timer(&h2dMs);
#endif
        cudaMemcpy(dOriginalPointX, hostPointX.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dOriginalPointY, hostPointY.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dOriginalPointZ, hostPointZ.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dOriginalIntensity, hostIntensity.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(
            dSortedOriginalIndices,
            sortedOriginalIndices.data(),
            static_cast<size_t>(n) * sizeof(int),
            cudaMemcpyHostToDevice
        );
        cudaMemcpy(dSortedPointX, sortedPointX.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dSortedPointY, sortedPointY.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dSortedPointZ, sortedPointZ.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(
            dUniqueCellKeys,
            uniqueCellKeys.data(),
            static_cast<size_t>(numCells) * sizeof(unsigned long long),
            cudaMemcpyHostToDevice
        );
        cudaMemcpy(dCellStarts, cellStarts.data(), static_cast<size_t>(numCells) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dCellEnds, cellEnds.data(), static_cast<size_t>(numCells) * sizeof(int), cudaMemcpyHostToDevice);
    }

    const int gridSize = (n + kBlockSize - 1) / kBlockSize;
    {
#ifdef A2_ENABLE_DEBUG_METRICS
        ScopedCudaTimer timer(&kernelMs);
#endif
        approxKnnKernel<<<gridSize, kBlockSize>>>(
            n,
            neighborCount,
            numCells,
            minX,
            minY,
            minZ,
            cellSize,
            minCandidateCount,
            std::min(n, kMaxCandidatesPerQuery),
            dOriginalPointX,
            dOriginalPointY,
            dOriginalPointZ,
            dOriginalIntensity,
            dSortedOriginalIndices,
            dSortedPointX,
            dSortedPointY,
            dSortedPointZ,
            dUniqueCellKeys,
            dCellStarts,
            dCellEnds,
            dOutputIntensities
        );
    }

    std::vector<int> hostOutputIntensities(n);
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

    writeApproxOutput(points, hostOutputIntensities);

    cudaFree(dOriginalPointX);
    cudaFree(dOriginalPointY);
    cudaFree(dOriginalPointZ);
    cudaFree(dOriginalIntensity);
    cudaFree(dSortedOriginalIndices);
    cudaFree(dSortedPointX);
    cudaFree(dSortedPointY);
    cudaFree(dSortedPointZ);
    cudaFree(dUniqueCellKeys);
    cudaFree(dCellStarts);
    cudaFree(dCellEnds);
    cudaFree(dOutputIntensities);

#ifdef A2_ENABLE_DEBUG_METRICS
    const auto cpuEnd = std::chrono::steady_clock::now();
    const double totalMs =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
    std::cout << "[approx_knn] n=" << n
              << ", k=" << k
              << ", neighborhood=" << neighborCount
              << ", num_cells=" << numCells
              << ", cell_size=" << cellSize << '\n';
    std::cout << "[approx_knn] search_radius=" << kMaxSearchRadius
              << ", min_candidates=" << minCandidateCount
              << ", candidate_cap=" << std::min(n, kMaxCandidatesPerQuery) << '\n';
    std::cout << "[approx_knn] preprocess ms: " << preprocessMs << '\n';
    std::cout << "[approx_knn] h2d ms: " << h2dMs << '\n';
    std::cout << "[approx_knn] kernel ms: " << kernelMs << '\n';
    std::cout << "[approx_knn] d2h ms: " << d2hMs << '\n';
    std::cout << "[approx_knn] total measured gpu path ms: " << (h2dMs + kernelMs + d2hMs) << '\n';
    std::cout << "[approx_knn] total wall-clock ms: " << totalMs << '\n';
#endif
}
