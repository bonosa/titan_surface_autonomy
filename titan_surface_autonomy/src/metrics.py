"""
metrics.py
----------
Process-quality metrics -- the numbers a manufacturing customer actually cares
about. Titan sells consistency, uniform coverage, and repeatability, so a
credible demo should quantify them, not just draw a pretty path.

  * coverage_fraction  : how much of the surface a tool of given radius reaches.
  * standoff_stats     : how tightly the tool holds its target distance from the
                          surface (proxy for uniform sanding pressure / spray).
  * registration_error : how far off our CAD-to-scan alignment is vs ground truth.
  * cycle_estimate     : rough process time from path length and feed rate.
"""

import numpy as np
from scipy.spatial import cKDTree
from geometry import rotation_angle_deg


def coverage_fraction(surface_points, contacts, tool_radius=15.0):
    """Fraction of surface points within `tool_radius` of any contact point."""
    tree = cKDTree(contacts)
    d, _ = tree.query(surface_points)
    return float(np.mean(d <= tool_radius))


def standoff_stats(surface_points, tool_positions, target_standoff):
    """
    For each tool position, measure the true distance to the nearest surface
    point and compare against the commanded standoff. Tight spread = consistent
    process. Returns (mean, std, max_abs_error) in mm.
    """
    tree = cKDTree(surface_points)
    d, _ = tree.query(tool_positions)
    err = d - target_standoff
    return float(d.mean()), float(err.std()), float(np.abs(err).max())


def registration_error(T_est, T_true):
    """
    Compare estimated vs ground-truth pose.
    Returns (rotation_error_deg, translation_error_mm).

    T_est maps CAD->scan(world). T_true also maps CAD->world. The residual
    transform T_true @ inv(T_est) should be identity if registration is perfect.
    """
    T_res = T_true @ np.linalg.inv(T_est)
    rot_err = rotation_angle_deg(T_res[:3, :3])
    trans_err = float(np.linalg.norm(T_res[:3, 3]))
    return rot_err, trans_err


def cycle_estimate(tool_positions, feed_mm_s=80.0):
    """Rough process time: total path length / feed rate. Returns (length_mm, seconds)."""
    seg = np.diff(tool_positions, axis=0)
    length = float(np.sum(np.linalg.norm(seg, axis=1)))
    return length, length / feed_mm_s
