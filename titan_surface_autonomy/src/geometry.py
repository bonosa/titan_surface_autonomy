"""
geometry.py
-----------
Small, dependency-light geometry helpers used across the pipeline:

  * SE(3) rigid transforms (4x4 matrices) -- how we represent "where the part
    is" and "where the tool should be".
  * Random poses -- to simulate a part placed in the cell at an unknown
    position/orientation (no precise fixturing).
  * Surface normal estimation via PCA -- the direction perpendicular to the
    surface at each point. Normals are what let the tool stay perpendicular to
    the part for uniform sanding pressure / coating coverage.

Everything is plain numpy/scipy so it runs anywhere.
"""

import numpy as np
from scipy.spatial import cKDTree


def rotation_matrix(rx, ry, rz):
    """Rotation matrix from XYZ Euler angles (radians)."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def make_transform(R, t):
    """Pack a 3x3 rotation R and 3-vector t into a 4x4 SE(3) matrix."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def apply_transform(T, points):
    """Apply a 4x4 transform to an (N,3) point set."""
    R, t = T[:3, :3], T[:3, 3]
    return points @ R.T + t


def random_pose(max_angle_deg=12.0, max_trans_mm=50.0, seed=None):
    """
    A random rigid pose, representing where a part happens to sit in the cell.
    Titan's whole value proposition is handling this WITHOUT hard fixturing,
    so we deliberately displace the part and let registration recover it.
    """
    rng = np.random.default_rng(seed)
    a = np.deg2rad(max_angle_deg)
    R = rotation_matrix(*rng.uniform(-a, a, 3))
    t = rng.uniform(-max_trans_mm, max_trans_mm, 3)
    return make_transform(R, t)


def estimate_normals(points, k=18, orient_up=True):
    """
    Estimate a unit surface normal at every point using local PCA.

    For each point we take its k nearest neighbors, fit a plane (the normal is
    the eigenvector of the smallest eigenvalue of the local covariance), and
    use that plane's normal. This is the standard way to get normals from a
    raw point cloud / scan.

    Returns (N,3) unit normals.
    """
    tree = cKDTree(points)
    # One batched neighbor query for all points.
    _, idx = tree.query(points, k=k)
    nbrs = points[idx]                          # (N, k, 3)
    centroids = nbrs.mean(axis=1, keepdims=True)
    centered = nbrs - centroids
    # Covariance per point: (N,3,3)
    cov = np.einsum('nki,nkj->nij', centered, centered) / k
    # Smallest-eigenvalue eigenvector = surface normal.
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]                  # column 0 = smallest eigval

    if orient_up:
        # Make normals point "outward" (here: +Z) so the tool approaches from
        # the correct side. A real scanner orients normals toward the sensor.
        flip = normals[:, 2] < 0
        normals[flip] *= -1.0

    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    return normals


def rotation_angle_deg(R):
    """The magnitude of a rotation matrix, in degrees (for error reporting)."""
    val = (np.trace(R) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(val, -1.0, 1.0)))
