"""
scan.py
-------
Simulates a real-world 3D scan of the part.

When a part arrives in Titan's workcell it is NOT in a known position, and a
scanner never gives you perfect data. So we take the nominal CAD points and:

  1. Sample a subset (a scanner sees a finite, irregular set of points).
  2. Add Gaussian sensor noise.
  3. Optionally drop some points (occlusion / missing data).
  4. Apply a random rigid pose (the part's unknown placement in the cell).

The pose we apply is the GROUND TRUTH that registration must recover. Keeping
it lets us measure exactly how well registration did.
"""

import numpy as np
from geometry import apply_transform, random_pose


def simulate_scan(cad_points, n_points=4000, noise_mm=0.4, dropout=0.10,
                  max_angle_deg=12.0, max_trans_mm=50.0, seed=1):
    """
    Returns
    -------
    scan_points : (M, 3) array
        The simulated scan, expressed in the WORLD/CELL frame.
    T_true : (4, 4) array
        Ground-truth transform that maps CAD-frame -> world-frame
        (i.e. where the part actually is).
    """
    rng = np.random.default_rng(seed)

    # 1. Sample points (scanner returns a finite set).
    n = min(n_points, len(cad_points))
    sel = rng.choice(len(cad_points), size=n, replace=False)
    pts = cad_points[sel].copy()

    # 2. Sensor noise.
    pts += rng.normal(0.0, noise_mm, pts.shape)

    # 3. Occlusion / missing data.
    if dropout > 0:
        keep = rng.random(len(pts)) > dropout
        pts = pts[keep]

    # 4. Unknown placement in the cell.
    T_true = random_pose(max_angle_deg, max_trans_mm, seed=seed + 7)
    scan_world = apply_transform(T_true, pts)

    return scan_world, T_true
