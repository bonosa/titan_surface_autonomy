"""
visualize.py
------------
Renders the figures that make the project legible (and shareable on LinkedIn).
Uses matplotlib's 3D backend, which works headless and saves PNGs anywhere --
no display or GPU required.

Figures produced:
  1. before_registration.png : CAD vs raw scan, badly misaligned (the problem)
  2. after_registration.png   : CAD snapped onto the scan by ICP (the fix)
  3. toolpath.png             : the auto-generated coverage path + surface normals
  4. metrics.png              : ICP convergence + standoff-consistency histogram
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")               # headless backend
import matplotlib.pyplot as plt


def _set_equal_3d(ax, pts):
    """Force equal aspect ratio so the part isn't visually distorted."""
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    center = (mins + maxs) / 2
    r = (maxs - mins).max() / 2 * 1.1
    ax.set_xlim(center[0] - r, center[0] + r)
    ax.set_ylim(center[1] - r, center[1] + r)
    ax.set_zlim(center[2] - r, center[2] + r)
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")


def plot_registration(cad, scan, title, path, elev=22, azim=-60):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(scan[:, 0], scan[:, 1], scan[:, 2], s=3, c="#C0392B",
               alpha=0.5, label="Scanned part (real)")
    ax.scatter(cad[:, 0], cad[:, 1], cad[:, 2], s=3, c="#2E86C1",
               alpha=0.5, label="CAD model")
    _set_equal_3d(ax, np.vstack([cad, scan]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_toolpath(surface, contacts, normals, tool_xyz, path,
                  every=12, elev=30, azim=-65):
    fig = plt.figure(figsize=(9, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(surface[:, 0], surface[:, 1], surface[:, 2], s=2,
               c="#BDC3C7", alpha=0.45, label="Part surface")

    # Toolpath colored by execution order so the snake pattern is visible.
    order = np.linspace(0, 1, len(tool_xyz))
    ax.scatter(tool_xyz[:, 0], tool_xyz[:, 1], tool_xyz[:, 2],
               c=order, cmap="viridis", s=6, label="Tool path")
    ax.plot(tool_xyz[:, 0], tool_xyz[:, 1], tool_xyz[:, 2],
            color="#34495E", lw=0.5, alpha=0.6)

    # Subsample surface normals as little arrows.
    s = contacts[::every]
    n = normals[::every] * 18.0
    ax.quiver(s[:, 0], s[:, 1], s[:, 2], n[:, 0], n[:, 1], n[:, 2],
              color="#27AE60", linewidth=0.8, label="Surface normals")

    _set_equal_3d(ax, np.vstack([surface, tool_xyz]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title("Auto-generated surface toolpath (no programming)")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_metrics(history, standoff_d, target_standoff, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))

    a1.plot(range(1, len(history) + 1), history, "o-", color="#2E86C1")
    a1.set_xlabel("ICP iteration"); a1.set_ylabel("Mean point error (mm)")
    a1.set_title("Registration convergence"); a1.grid(alpha=0.3)

    a2.hist(standoff_d, bins=30, color="#27AE60", alpha=0.8)
    a2.axvline(target_standoff, color="#C0392B", ls="--",
               label=f"target = {target_standoff:.0f} mm")
    a2.set_xlabel("Actual tool standoff (mm)"); a2.set_ylabel("waypoints")
    a2.set_title("Standoff consistency"); a2.legend(); a2.grid(alpha=0.3)

    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
