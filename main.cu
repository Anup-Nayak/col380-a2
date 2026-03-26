#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include "algorithms.h"

namespace {

void loadInput(const std::string& inputFile, int& n, int& k, int& T, std::vector<Point>& points) {
    std::ifstream in(inputFile);
    if (!in.is_open()) {
        std::cerr << "Error opening input file: " << inputFile << std::endl;
        std::exit(1);
    }

    in >> n >> k >> T;

    points.resize(n);
    for (int i = 0; i < n; ++i) {
        in >> points[i].x >> points[i].y >> points[i].z >> points[i].intensity;
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: ./a2 <input_file> <mode: knn|approx_knn|kmeans>" << std::endl;
        return 1;
    }

    std::string inputFile = argv[1];
    std::string mode = argv[2];

    int n = 0;
    int k = 0;
    int T = 0;
    std::vector<Point> points;
    loadInput(inputFile, n, k, T, points);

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
