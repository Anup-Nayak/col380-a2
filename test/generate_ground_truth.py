"""
generate_ground_truth.py
------------------------
Generates true_knn.txt and true_kmeans.txt from ../input.txt.
Run this once before using tester.py.

Usage:
    cd test/
    python generate_ground_truth.py
"""

import numpy as np
from scipy.spatial import KDTree
import os
import sys


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_input(filename="../input.txt"):
    if not os.path.exists(filename):
        print(f"[ERROR] '{filename}' not found. Make sure input.txt is in the parent directory.")
        sys.exit(1)

    with open(filename, "r") as f:
        lines = f.readlines()

    n = int(lines[0].strip())
    k = int(lines[1].strip())
    T = int(lines[2].strip())

    points = []
    for i in range(3, 3 + n):
        parts = list(map(int, lines[i].split()))
        assert len(parts) == 4, f"Malformed line {i + 1}: {lines[i]}"
        points.append(parts)

    return n, k, T, np.array(points)


# ---------------------------------------------------------------------------
# Intensity remapping  (shared by KNN and K-Means)
# ---------------------------------------------------------------------------

def apply_remapping(intensity, neighborhood_intensities, m):
    """
    Perform local histogram equalisation for a single point.

    Parameters
    ----------
    intensity              : int   – original intensity of the point
    neighborhood_intensities : array-like of int – intensities of the
                               neighbourhood (including the point itself)
    m                      : int   – denominator term in the formula
                               (k+1 for KNN / cluster size for K-Means)
    """
    # Build histogram over [0, 255]
    hist = np.zeros(256, dtype=np.int64)
    for v in neighborhood_intensities:
        hist[v] += 1

    cdf = hist.cumsum()

    # c_min = smallest non-zero CDF value
    nonzero = cdf[cdf > 0]
    c_min = int(nonzero[0]) if len(nonzero) > 0 else 0

    # Edge-case: m == c_min → keep original intensity
    if m == c_min:
        return int(intensity)

    new_i = int(np.floor(((cdf[intensity] - c_min) / (m - c_min)) * 255))
    return int(np.clip(new_i, 0, 255))


# ---------------------------------------------------------------------------
# KNN ground truth
# ---------------------------------------------------------------------------

def lex_key(coord):
    """Return a tuple suitable for lexicographic tie-breaking."""
    return (int(coord[0]), int(coord[1]), int(coord[2]))


def trunc_divide_vector(sum_vector, count):
    """
    Match C/C++ integer division semantics for possibly negative coordinates.
    Python/NumPy // floors toward -inf for negatives, which does not match
    int_sum / int_count in C/CUDA where division truncates toward zero.
    """
    return np.trunc(sum_vector.astype(np.float64) / count).astype(np.int64)


def run_knn_sequential(n, k, points, out_file="true_knn.txt"):
    """
    Exact KNN with lexicographic tie-breaking on equidistant neighbours.
    Neighbourhood = k nearest neighbours + the point itself  →  k+1 points.
    m = k + 1
    """
    print(f"  Computing exact KNN (k={k}, neighbourhood size={k + 1}) …")

    coords      = points[:, :3].astype(np.int64)
    intensities = points[:, 3]
    m           = k + 1        # as per the spec update

    tree = KDTree(coords)
    results = []

    for i in range(n):
        # Query k+1 neighbours so that we get the point itself plus k others
        dists, idx = tree.query(coords[i], k=m)

        # --- Tie-breaking for the last slot(s) ---
        # scipy returns indices already sorted by distance; if the m-th and
        # (m+1)-th neighbour are equidistant we must pick the lexically smaller
        # one.  We re-examine the boundary.
        boundary_dist = dists[-1]
        # Collect all points at exactly boundary_dist
        all_dists = np.sum((coords - coords[i]) ** 2, axis=1)
        tied = np.where(all_dists == int(round(boundary_dist ** 2)))[0]

        if len(tied) > 1:
            # Sort tied candidates lexicographically and keep only what we need
            tied_sorted = sorted(tied.tolist(), key=lambda j: lex_key(coords[j]))
            # How many boundary slots are in our current selection?
            boundary_slots = int(np.sum(dists == boundary_dist))
            # Replace the boundary slots with the lex-first candidates
            non_boundary_idx = idx[dists < boundary_dist].tolist()
            chosen = non_boundary_idx + tied_sorted[:boundary_slots]
            idx = np.array(chosen[:m])

        neighbor_intensities = intensities[idx]
        new_i = apply_remapping(int(intensities[i]), neighbor_intensities, m)
        results.append(f"{coords[i][0]} {coords[i][1]} {coords[i][2]} {new_i}")

    with open(out_file, "w") as f:
        f.write("\n".join(results) + "\n")

    print(f"  → Written to '{out_file}'")


# ---------------------------------------------------------------------------
# K-Means ground truth
# ---------------------------------------------------------------------------

def run_kmeans_sequential(n, k, T, points, out_file="true_kmeans.txt"):
    """
    K-Means with:
      - integer centroid initialisation (first k points)
      - integer division for centroid update
      - lexicographic tie-breaking on equidistant centroids
      - local histogram per cluster, m = cluster size
    """
    print(f"  Computing K-Means (k={k}, T={T}) …")

    coords      = points[:, :3].astype(np.int64)
    intensities = points[:, 3]

    # Initialise centroids with the first k points
    centroids   = coords[:k].copy()           # shape (k, 3), integer
    assignments = np.full(n, -1, dtype=int)

    for iteration in range(T):
        # --- Assignment step ---
        new_assignments = np.zeros(n, dtype=int)
        for i in range(n):
            sq_dists = np.sum((centroids - coords[i]) ** 2, axis=1)
            min_dist = sq_dists.min()
            candidates = np.where(sq_dists == min_dist)[0]

            if len(candidates) == 1:
                new_assignments[i] = candidates[0]
            else:
                # Lex tie-break: pick the centroid with the smallest (x,y,z)
                new_assignments[i] = min(
                    candidates.tolist(), key=lambda c: lex_key(centroids[c])
                )

        # --- Convergence check ---
        if np.array_equal(new_assignments, assignments):
            print(f"    Converged after {iteration} iteration(s).")
            assignments = new_assignments
            break
        assignments = new_assignments

        # --- Update step (integer division) ---
        new_centroids = np.zeros_like(centroids)
        for c in range(k):
            cluster_pts = coords[assignments == c]
            if len(cluster_pts) > 0:
                new_centroids[c] = trunc_divide_vector(np.sum(cluster_pts, axis=0), len(cluster_pts))
            else:
                new_centroids[c] = centroids[c]   # keep old centroid if empty
        centroids = new_centroids

    # --- Intensity remapping ---
    results = []
    for i in range(n):
        c            = assignments[i]
        cluster_ints = intensities[assignments == c]
        m            = len(cluster_ints)
        new_i        = apply_remapping(int(intensities[i]), cluster_ints, m)
        results.append(f"{coords[i][0]} {coords[i][1]} {coords[i][2]} {new_i}")

    with open(out_file, "w") as f:
        f.write("\n".join(results) + "\n")

    print(f"  → Written to '{out_file}'")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print("  Ground-Truth Generator")
    print("=" * 55)

    n, k, T, points = load_input("../input.txt")
    print(f"Loaded input.txt  →  n={n}, k={k}, T={T}\n")

    print("[1/2] KNN")
    run_knn_sequential(n, k, points, out_file="true_knn.txt")

    print()
    print("[2/2] K-Means")
    run_kmeans_sequential(n, k, T, points, out_file="true_kmeans.txt")

    print()
    print("Done. Files created:")
    print("  test/true_knn.txt")
    print("  test/true_kmeans.txt")
    print()
    print("NOTE: true_knn.txt is also used as the ground truth for Approx KNN.")
    print("=" * 55)
