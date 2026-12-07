# Copyright 2026 henlamp. SPDX-License-Identifier: Apache-2.0
from qhull_mojo import convex_hull
from std.collections import List

def main() raises:
    var points: List[Float64] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    var hull = convex_hull(points, 3)
    if len(hull.vertex_indices) != 4 or hull.facet_count != 4 or abs(hull.volume - 1.0 / 6.0) > 1e-13:
        raise Error("Incorrect tetrahedron")
