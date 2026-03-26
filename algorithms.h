#ifndef ALGORITHMS_H
#define ALGORITHMS_H

#include <vector>

#include "utils.h"

void run_knn(int n, int k, const std::vector<Point>& points);
void run_approx_knn(int n, int k, const std::vector<Point>& points);
void run_kmeans(int n, int k, int T, const std::vector<Point>& points);

#endif
