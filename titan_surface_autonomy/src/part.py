"""
part.py
--------
Creates the NOMINAL 3D part (the "CAD model").

Titan's workflow starts with a 3D model of the part you want to process
(sand / grind / inspect / coat). Here we generate a synthetic curved panel
that stands in for an aircraft skin or radome section -- exactly the kind of
gently curved aerospace surface Titan works on.

In a real project you would instead load a CAD mesh (STL/STEP/PLY). The rest
of the pipeline does not care where the points came from, so swapping in a
real part later is trivial.

All units are millimeters (mm).
"""

import numpy as np


def make_panel(length=300.0, width=200.0, nx=70, ny=50,
               curvature=0.0008, bump_height=8.0, seed=0):
    """
    Build a curved rectangular panel as a dense point cloud.

    The base shape is a cylindrical curve (like the side of a fuselage),
    plus two Gaussian "bumps" that act as surface features / repairs so the
    geometry is not perfectly smooth -- this makes registration and toolpath
    following a real problem instead of a trivial flat plane.

    Returns
    -------
    points : (N, 3) float array
        The nominal CAD surface points, centered on the origin.
    """
    rng = np.random.default_rng(seed)

    # Grid in the part's local X-Y plane, centered on the origin.
    xs = np.linspace(-length / 2, length / 2, nx)
    ys = np.linspace(-width / 2, width / 2, ny)
    gx, gy = np.meshgrid(xs, ys)

    # Base curvature: a gentle parabolic arch across the length (Z = c * X^2).
    gz = curvature * gx ** 2

    # Add a couple of localized bumps (surface features to process).
    for (bx, by, amp, sigma) in [
        (60.0, -30.0, bump_height, 35.0),
        (-80.0, 40.0, -bump_height * 0.6, 45.0),
    ]:
        gz += amp * np.exp(-(((gx - bx) ** 2 + (gy - by) ** 2) / (2 * sigma ** 2)))

    points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Tiny manufacturing variation so the CAD isn't mathematically perfect.
    points += rng.normal(0, 0.05, points.shape)
    return points


if __name__ == "__main__":
    pts = make_panel()
    print(f"Generated nominal part: {pts.shape[0]} points")
    print(f"Bounds X: [{pts[:,0].min():.1f}, {pts[:,0].max():.1f}] mm")
    print(f"Bounds Y: [{pts[:,1].min():.1f}, {pts[:,1].max():.1f}] mm")
    print(f"Bounds Z: [{pts[:,2].min():.1f}, {pts[:,2].max():.1f}] mm")
