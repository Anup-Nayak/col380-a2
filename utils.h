#ifndef UTILS_H
#define UTILS_H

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

#endif