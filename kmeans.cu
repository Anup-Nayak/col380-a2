#include <cuda_runtime.h>

#include <iostream>
#include <fstream>
#include <vector>

#include "algorithms.h"

namespace {

constexpr int kBlockSize = 256;
constexpr size_t kSharedCentroidLimitBytes = 48 * 1024;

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

    std::cout << "[kmeans] GPU device: " << device
              << " (" << props.name << ")\n";
    std::cout << "[kmeans] SMs: " << props.multiProcessorCount
              << ", sharedMemPerBlock: " << props.sharedMemPerBlock
              << ", maxThreadsPerBlock: " << props.maxThreadsPerBlock << '\n';
}

#endif

__device__ inline bool isLexicographicallySmallerCoords(
    int ax, int ay, int az,
    int bx, int by, int bz
) {
    if (ax != bx) return ax < bx;
    if (ay != by) return ay < by;
    return az < bz;
}

__device__ inline long long atomicAddLongLong(long long* address, long long value) {
    unsigned long long* addressAsUll = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *addressAsUll;
    unsigned long long assumed;

    do {
        assumed = old;
        old = atomicCAS(
            addressAsUll,
            assumed,
            static_cast<unsigned long long>(
                static_cast<long long>(assumed) + value
            )
        );
    } while (assumed != old);

    return static_cast<long long>(old);
}

__global__ void assignPointsKernel(
    int n,
    int k,
    const int* pointX,
    const int* pointY,
    const int* pointZ,
    const int* centroidX,
    const int* centroidY,
    const int* centroidZ,
    int* assignments,
    int* changed,
    int useSharedCentroids
) {
    extern __shared__ int sharedCentroids[];

    int* sharedX = sharedCentroids;
    int* sharedY = sharedX + k;
    int* sharedZ = sharedY + k;

    if (useSharedCentroids) {
        for (int idx = threadIdx.x; idx < k; idx += blockDim.x) {
            sharedX[idx] = centroidX[idx];
            sharedY[idx] = centroidY[idx];
            sharedZ[idx] = centroidZ[idx];
        }
        __syncthreads();
    }

    const int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= n) {
        return;
    }

    const int px = pointX[pointIdx];
    const int py = pointY[pointIdx];
    const int pz = pointZ[pointIdx];

    long long bestDistance = -1;
    int bestCluster = 0;
    int bestX = 0;
    int bestY = 0;
    int bestZ = 0;

    for (int cluster = 0; cluster < k; ++cluster) {
        const int cx = useSharedCentroids ? sharedX[cluster] : centroidX[cluster];
        const int cy = useSharedCentroids ? sharedY[cluster] : centroidY[cluster];
        const int cz = useSharedCentroids ? sharedZ[cluster] : centroidZ[cluster];

        const long long dx = static_cast<long long>(px) - static_cast<long long>(cx);
        const long long dy = static_cast<long long>(py) - static_cast<long long>(cy);
        const long long dz = static_cast<long long>(pz) - static_cast<long long>(cz);
        const long long distance = dx * dx + dy * dy + dz * dz;

        if (bestDistance == -1 || distance < bestDistance ||
            (distance == bestDistance &&
             isLexicographicallySmallerCoords(cx, cy, cz, bestX, bestY, bestZ))) {
            bestDistance = distance;
            bestCluster = cluster;
            bestX = cx;
            bestY = cy;
            bestZ = cz;
        }
    }

    if (assignments[pointIdx] != bestCluster) {
        assignments[pointIdx] = bestCluster;
        atomicExch(changed, 1);
    }
}

__global__ void accumulateClustersKernel(
    int n,
    const int* pointX,
    const int* pointY,
    const int* pointZ,
    const int* assignments,
    long long* sumX,
    long long* sumY,
    long long* sumZ,
    int* clusterCounts
) {
    const int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= n) {
        return;
    }

    const int cluster = assignments[pointIdx];
    atomicAddLongLong(&sumX[cluster], static_cast<long long>(pointX[pointIdx]));
    atomicAddLongLong(&sumY[cluster], static_cast<long long>(pointY[pointIdx]));
    atomicAddLongLong(&sumZ[cluster], static_cast<long long>(pointZ[pointIdx]));
    atomicAdd(&clusterCounts[cluster], 1);
}

__global__ void finalizeCentroidsKernel(
    int k,
    const long long* sumX,
    const long long* sumY,
    const long long* sumZ,
    const int* clusterCounts,
    int* centroidX,
    int* centroidY,
    int* centroidZ
) {
    const int cluster = blockIdx.x * blockDim.x + threadIdx.x;
    if (cluster >= k) {
        return;
    }

    const int count = clusterCounts[cluster];
    if (count > 0) {
        centroidX[cluster] = static_cast<int>(sumX[cluster] / count);
        centroidY[cluster] = static_cast<int>(sumY[cluster] / count);
        centroidZ[cluster] = static_cast<int>(sumZ[cluster] / count);
    }
}

__global__ void buildClusterHistogramsKernel(
    int n,
    const int* intensities,
    const int* assignments,
    int* histograms
) {
    const int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= n) {
        return;
    }

    const int cluster = assignments[pointIdx];
    const int intensity = intensities[pointIdx];
    atomicAdd(&histograms[cluster * 256 + intensity], 1);
}

__global__ void remapClusterIntensitiesKernel(
    int n,
    const int* intensities,
    const int* assignments,
    const int* clusterCounts,
    const int* histograms,
    int* outputIntensities
) {
    const int pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx >= n) {
        return;
    }

    const int cluster = assignments[pointIdx];
    const int intensity = intensities[pointIdx];
    const int* clusterHistogram = histograms + cluster * 256;

    int cdfAtIntensity = 0;
    int cMin = 0;
    for (int value = 0; value <= intensity; ++value) {
        cdfAtIntensity += clusterHistogram[value];
        if (cMin == 0 && cdfAtIntensity > 0) {
            cMin = cdfAtIntensity;
        }
    }

    if (cMin == 0) {
        for (int value = intensity + 1; value < 256; ++value) {
            cdfAtIntensity += clusterHistogram[value];
            if (cdfAtIntensity > 0) {
                cMin = cdfAtIntensity;
                break;
            }
        }
    }

    outputIntensities[pointIdx] = remapIntensityFromCdf(
        intensity,
        cdfAtIntensity,
        cMin,
        clusterCounts[cluster]
    );
}

void writeKMeansOutput(const std::vector<Point>& points, const std::vector<int>& outputIntensities) {
    std::ofstream out("kmeans.txt");
    for (size_t i = 0; i < points.size(); ++i) {
        out << points[i].x << ' '
            << points[i].y << ' '
            << points[i].z << ' '
            << outputIntensities[i] << '\n';
    }
}

}  // namespace

void run_kmeans(int n, int k, int T, const std::vector<Point>& points) {
#ifdef A2_ENABLE_DEBUG_METRICS
    printActiveDeviceInfo();
#endif

    std::vector<int> hostPointX(n);
    std::vector<int> hostPointY(n);
    std::vector<int> hostPointZ(n);
    std::vector<int> hostIntensity(n);
    std::vector<int> hostCentroidX(k);
    std::vector<int> hostCentroidY(k);
    std::vector<int> hostCentroidZ(k);
    std::vector<int> hostOutputIntensities(n);

    for (int i = 0; i < n; ++i) {
        hostPointX[i] = points[i].x;
        hostPointY[i] = points[i].y;
        hostPointZ[i] = points[i].z;
        hostIntensity[i] = points[i].intensity;
    }

    for (int cluster = 0; cluster < k; ++cluster) {
        hostCentroidX[cluster] = points[cluster].x;
        hostCentroidY[cluster] = points[cluster].y;
        hostCentroidZ[cluster] = points[cluster].z;
    }

    int* dPointX = nullptr;
    int* dPointY = nullptr;
    int* dPointZ = nullptr;
    int* dIntensity = nullptr;
    int* dCentroidX = nullptr;
    int* dCentroidY = nullptr;
    int* dCentroidZ = nullptr;
    int* dAssignments = nullptr;
    int* dChanged = nullptr;
    int* dClusterCounts = nullptr;
    int* dHistograms = nullptr;
    int* dOutputIntensities = nullptr;
    long long* dSumX = nullptr;
    long long* dSumY = nullptr;
    long long* dSumZ = nullptr;

    cudaMalloc(&dPointX, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dPointY, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dPointZ, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dIntensity, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dCentroidX, static_cast<size_t>(k) * sizeof(int));
    cudaMalloc(&dCentroidY, static_cast<size_t>(k) * sizeof(int));
    cudaMalloc(&dCentroidZ, static_cast<size_t>(k) * sizeof(int));
    cudaMalloc(&dAssignments, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dChanged, sizeof(int));
    cudaMalloc(&dClusterCounts, static_cast<size_t>(k) * sizeof(int));
    cudaMalloc(&dHistograms, static_cast<size_t>(k) * 256 * sizeof(int));
    cudaMalloc(&dOutputIntensities, static_cast<size_t>(n) * sizeof(int));
    cudaMalloc(&dSumX, static_cast<size_t>(k) * sizeof(long long));
    cudaMalloc(&dSumY, static_cast<size_t>(k) * sizeof(long long));
    cudaMalloc(&dSumZ, static_cast<size_t>(k) * sizeof(long long));

    cudaMemcpy(dPointX, hostPointX.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dPointY, hostPointY.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dPointZ, hostPointZ.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dIntensity, hostIntensity.data(), static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dCentroidX, hostCentroidX.data(), static_cast<size_t>(k) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dCentroidY, hostCentroidY.data(), static_cast<size_t>(k) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dCentroidZ, hostCentroidZ.data(), static_cast<size_t>(k) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(dAssignments, 0xFF, static_cast<size_t>(n) * sizeof(int));

    const int pointGridSize = (n + kBlockSize - 1) / kBlockSize;
    const int clusterGridSize = (k + kBlockSize - 1) / kBlockSize;
    const size_t sharedCentroidBytes = static_cast<size_t>(3) * k * sizeof(int);
    const int useSharedCentroids = sharedCentroidBytes <= kSharedCentroidLimitBytes ? 1 : 0;
    const size_t assignmentSharedBytes = useSharedCentroids ? sharedCentroidBytes : 0;

#ifdef A2_ENABLE_DEBUG_METRICS
    float totalMs = 0.0f;
    float setupMs = 0.0f;
    float assignmentMs = 0.0f;
    float accumulationMs = 0.0f;
    float finalizeMs = 0.0f;
    float histogramMs = 0.0f;
    float remapMs = 0.0f;
    float downloadMs = 0.0f;
    int iterationsRun = 0;
    {
        ScopedCudaTimer timer(&setupMs);
#endif

    int hostChanged = 1;
    for (int iteration = 0; iteration < T; ++iteration) {
        cudaMemset(dChanged, 0, sizeof(int));

#ifdef A2_ENABLE_DEBUG_METRICS
        float iterAssignmentMs = 0.0f;
        {
            ScopedCudaTimer timer(&iterAssignmentMs);
#endif
        assignPointsKernel<<<pointGridSize, kBlockSize, assignmentSharedBytes>>>(
            n,
            k,
            dPointX,
            dPointY,
            dPointZ,
            dCentroidX,
            dCentroidY,
            dCentroidZ,
            dAssignments,
            dChanged,
            useSharedCentroids
        );
#ifdef A2_ENABLE_DEBUG_METRICS
        }
        assignmentMs += iterAssignmentMs;
#endif

        cudaMemcpy(&hostChanged, dChanged, sizeof(int), cudaMemcpyDeviceToHost);
#ifdef A2_ENABLE_DEBUG_METRICS
        ++iterationsRun;
#endif
        if (!hostChanged) {
            break;
        }

        cudaMemset(dSumX, 0, static_cast<size_t>(k) * sizeof(long long));
        cudaMemset(dSumY, 0, static_cast<size_t>(k) * sizeof(long long));
        cudaMemset(dSumZ, 0, static_cast<size_t>(k) * sizeof(long long));
        cudaMemset(dClusterCounts, 0, static_cast<size_t>(k) * sizeof(int));

#ifdef A2_ENABLE_DEBUG_METRICS
        float iterAccumulationMs = 0.0f;
        {
            ScopedCudaTimer timer(&iterAccumulationMs);
#endif
        accumulateClustersKernel<<<pointGridSize, kBlockSize>>>(
            n,
            dPointX,
            dPointY,
            dPointZ,
            dAssignments,
            dSumX,
            dSumY,
            dSumZ,
            dClusterCounts
        );
#ifdef A2_ENABLE_DEBUG_METRICS
        }
        accumulationMs += iterAccumulationMs;

        float iterFinalizeMs = 0.0f;
        {
            ScopedCudaTimer timer(&iterFinalizeMs);
#endif

        finalizeCentroidsKernel<<<clusterGridSize, kBlockSize>>>(
            k,
            dSumX,
            dSumY,
            dSumZ,
            dClusterCounts,
            dCentroidX,
            dCentroidY,
            dCentroidZ
        );
#ifdef A2_ENABLE_DEBUG_METRICS
        }
        finalizeMs += iterFinalizeMs;
#endif
    }

    cudaMemset(dClusterCounts, 0, static_cast<size_t>(k) * sizeof(int));
    cudaMemset(dSumX, 0, static_cast<size_t>(k) * sizeof(long long));
    cudaMemset(dSumY, 0, static_cast<size_t>(k) * sizeof(long long));
    cudaMemset(dSumZ, 0, static_cast<size_t>(k) * sizeof(long long));
    cudaMemset(dHistograms, 0, static_cast<size_t>(k) * 256 * sizeof(int));

#ifdef A2_ENABLE_DEBUG_METRICS
    float finalAccumulationMs = 0.0f;
    {
        ScopedCudaTimer timer(&finalAccumulationMs);
#endif
    accumulateClustersKernel<<<pointGridSize, kBlockSize>>>(
        n,
        dPointX,
        dPointY,
        dPointZ,
        dAssignments,
        dSumX,
        dSumY,
        dSumZ,
        dClusterCounts
    );
#ifdef A2_ENABLE_DEBUG_METRICS
    }
    accumulationMs += finalAccumulationMs;

    {
        ScopedCudaTimer timer(&histogramMs);
#endif

    buildClusterHistogramsKernel<<<pointGridSize, kBlockSize>>>(
        n,
        dIntensity,
        dAssignments,
        dHistograms
    );
#ifdef A2_ENABLE_DEBUG_METRICS
    }

    {
        ScopedCudaTimer timer(&remapMs);
#endif

    remapClusterIntensitiesKernel<<<pointGridSize, kBlockSize>>>(
        n,
        dIntensity,
        dAssignments,
        dClusterCounts,
        dHistograms,
        dOutputIntensities
    );
#ifdef A2_ENABLE_DEBUG_METRICS
    }

    {
        ScopedCudaTimer timer(&downloadMs);
#endif

    cudaMemcpy(
        hostOutputIntensities.data(),
        dOutputIntensities,
        static_cast<size_t>(n) * sizeof(int),
        cudaMemcpyDeviceToHost
    );
#ifdef A2_ENABLE_DEBUG_METRICS
    }
    }

    totalMs = setupMs + assignmentMs + accumulationMs + finalizeMs + histogramMs + remapMs + downloadMs;

    std::cout << "[kmeans] n=" << n
              << ", k=" << k
              << ", T=" << T
              << ", iterations=" << iterationsRun << '\n';
    std::cout << "[kmeans] shared centroid cache: "
              << (useSharedCentroids ? "enabled" : "disabled")
              << " (" << sharedCentroidBytes << " bytes)\n";
    std::cout << "[kmeans] setup ms: " << setupMs << '\n';
    std::cout << "[kmeans] assignment ms: " << assignmentMs << '\n';
    std::cout << "[kmeans] accumulation ms: " << accumulationMs << '\n';
    std::cout << "[kmeans] finalize ms: " << finalizeMs << '\n';
    std::cout << "[kmeans] histogram ms: " << histogramMs << '\n';
    std::cout << "[kmeans] remap ms: " << remapMs << '\n';
    std::cout << "[kmeans] download ms: " << downloadMs << '\n';
    std::cout << "[kmeans] total measured gpu path ms: " << totalMs << '\n';
#endif

    writeKMeansOutput(points, hostOutputIntensities);

    cudaFree(dPointX);
    cudaFree(dPointY);
    cudaFree(dPointZ);
    cudaFree(dIntensity);
    cudaFree(dCentroidX);
    cudaFree(dCentroidY);
    cudaFree(dCentroidZ);
    cudaFree(dAssignments);
    cudaFree(dChanged);
    cudaFree(dClusterCounts);
    cudaFree(dHistograms);
    cudaFree(dOutputIntensities);
    cudaFree(dSumX);
    cudaFree(dSumY);
    cudaFree(dSumZ);
}
