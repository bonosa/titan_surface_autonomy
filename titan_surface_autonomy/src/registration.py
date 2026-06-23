"""
registration.py
---------------
Aligns the nominal CAD model to the actual scanned part.

This is THE core of "adaptive autonomy without fixturing." Because the part is
sitting at an unknown pose, we have to figure out the rigid transform that maps
our CAD model onto the real scanned points. Once we know that transform, every
toolpath we generate on the CAD will land correctly on the real part.

We use ICP (Iterative Closest Point), implemented from scratch so the logic is
transparent:

    repeat:
        1. For each source point, find the nearest target point (correspondences).
        2. Solve for the best rigid transform aligning those pairs (SVD / Kabsch).
        3. Apply it. Stop when the improvement is tiny.

In production you'd typically use Open3D / PCL ICP (point-to-plane, with a
RANSAC + FPFH global init for large displacements). This from-scratch version
shows the underlying math and runs with only numpy/scipy.
"""

import numpy as np
from scipy.spatial import cKDTree
from geometry import make_transform


def best_fit_rigid(A, B):
    """
    Kabsch/Umeyama: best rigid transform (R, t) mapping points A onto points B,
    where A and B are corresponded (row i of A pairs with row i of B).
    """
    cA, cB = A.mean(axis=0), B.mean(axis=0)
    AA, BB = A - cA, B - cB
    H = AA.T @ BB
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:          # guard against a reflection
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cB - R @ cA
    return R, t


def register_icp(source, target, max_iter=60, tol=1e-5, trim=0.85):
    """
    Align `source` (CAD points) onto `target` (scan points).

    trim : keep only the best `trim` fraction of correspondences each iteration
           (a simple robust/trimmed ICP that ignores outliers & missing data).

    Returns
    -------
    T : (4,4) estimated transform mapping source -> target.
    rmse : final inlier RMSE (mm).
    history : list of per-iteration mean errors (for plotting convergence).
    """
    src = source.copy()
    T = np.eye(4)

    # --- Coarse initialization: align centroids ---------------------------
    # ICP only converges if the two clouds start reasonably close. Snapping the
    # source centroid onto the target centroid removes the gross translation and
    # leaves mostly rotation for ICP to solve -- a standard, cheap warm start.
    t0 = target.mean(axis=0) - src.mean(axis=0)
    src = src + t0
    T = make_transform(np.eye(3), t0) @ T

    tree = cKDTree(target)
    history = []
    prev = np.inf

    for _ in range(max_iter):
        dist, idx = tree.query(src)            # nearest target for each source
        # Trimmed correspondences: ignore the worst matches (outliers/missing).
        thresh = np.quantile(dist, trim)
        mask = dist <= thresh

        R, t = best_fit_rigid(src[mask], target[idx[mask]])
        src = src @ R.T + t
        T = make_transform(R, t) @ T

        err = dist[mask].mean()
        history.append(err)
        if abs(prev - err) < tol:
            break
        prev = err

    # Final inlier RMSE.
    dist, idx = tree.query(src)
    thresh = np.quantile(dist, trim)
    inliers = dist[dist <= thresh]
    rmse = float(np.sqrt(np.mean(inliers ** 2)))
    return T, rmse, history
