#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <omp.h>
#include "utils.h"

// Forward declarations of functions in other .cu files
void run_knn(int n, int k, const std::vector<Point>& points);
void run_approx_knn(int n, int k, const std::vector<Point>& points);
void run_kmeans(int n, int k, int T, const std::vector<Point>& points);

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: ./a2 <input_file> <mode: knn|approx_knn|kmeans>" << std::endl;
        return 1;
    }

    std::string inputFile = argv[1];
    std::string mode = argv[2];

    std::ifstream in(inputFile);
    if (!in.is_open()) {
        std::cerr << "Error opening file" << std::endl;
        return 1;
    }

    int n, k, T;
    in >> n >> k >> T;

    std::vector<Point> points(n);
    // Reading point data: x, y, z, Intensity [cite: 66, 69]
    for (int i = 0; i < n; ++i) {
        in >> points[i].x >> points[i].y >> points[i].z >> points[i].intensity;
    }
    in.close();

    if (mode == "knn") {
        run_knn(n, k, points);
    } else if (mode == "approx_knn") {
        run_approx_knn(n, k, points);
    } else if (mode == "kmeans") {
        run_kmeans(n, k, T, points);
    } else {
        std::cerr << "Invalid mode. Use knn, approx_knn, or kmeans." << std::endl;
        return 1;
    }

    return 0;
}