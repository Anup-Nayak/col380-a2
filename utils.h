#ifndef UTILS_H
#define UTILS_H

#include <cmath>

constexpr int kIntensityMin = 0;
constexpr int kIntensityMax = 255;

struct Point {
    int x, y, z;
    int intensity;
};

// Helper for lexical comparison as required for ties 
__host__ __device__ inline bool isLexicallySmaller(const Point& a, const Point& b) {
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    return a.z < b.z;
}

__host__ __device__ inline long long squaredDistance(const Point& a, const Point& b) {
    const long long dx = static_cast<long long>(a.x) - static_cast<long long>(b.x);
    const long long dy = static_cast<long long>(a.y) - static_cast<long long>(b.y);
    const long long dz = static_cast<long long>(a.z) - static_cast<long long>(b.z);
    return dx * dx + dy * dy + dz * dz;
}

__host__ __device__ inline int clipIntensity(int intensity) {
    if (intensity < kIntensityMin) return kIntensityMin;
    if (intensity > kIntensityMax) return kIntensityMax;
    return intensity;
}

__host__ __device__ inline int remapIntensityFromCdf(
    int originalIntensity,
    int cdfAtIntensity,
    int cMin,
    int m
) {
    if (m == cMin) return originalIntensity;
    const double numerator = static_cast<double>(cdfAtIntensity - cMin);
    const double denominator = static_cast<double>(m - cMin);
    const double scaled = (numerator / denominator) * 255.0;
    return clipIntensity(static_cast<int>(floor(scaled)));
}

#endif
