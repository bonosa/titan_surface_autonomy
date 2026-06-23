"""
animate.py  (optional -- great for a LinkedIn clip)
---------------------------------------------------
Re-runs the pipeline and renders a GIF of the tool frame sweeping along the
auto-generated path, staying perpendicular to the surface. Needs Pillow
(`pip install pillow`), which matplotlib uses to write the GIF.

Run:  python animate.py
Output: outputs/sweep.gif
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from part import make_panel
from scan import simulate_scan
from toolpath import plan_toolpath, path_polyline
from geometry import estimate_normals

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)


def main():
    cad = make_panel()
    scan, _ = simulate_scan(cad)
    normals = estimate_normals(scan)
    poses, contacts, _ = plan_toolpath(scan, normals=normals)
    xyz = path_polyline(poses)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(scan[:, 0], scan[:, 1], scan[:, 2], s=2, c="#BDC3C7", alpha=0.4)
    ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
    ax.view_init(elev=32, azim=-65)
    ax.set_title("Tool executing the auto-planned path")

    trail, = ax.plot([], [], [], color="#2E86C1", lw=1.5)
    tip = ax.scatter([], [], [], c="#C0392B", s=60)
    quiv = [None]

    # Show every Nth pose to keep the GIF small/fast.
    step = max(1, len(poses) // 120)
    frames = list(range(0, len(poses), step))

    def update(i):
        seg = xyz[:i + 1]
        trail.set_data(seg[:, 0], seg[:, 1])
        trail.set_3d_properties(seg[:, 2])
        tip._offsets3d = (xyz[i:i+1, 0], xyz[i:i+1, 1], xyz[i:i+1, 2])
        if quiv[0] is not None:
            quiv[0].remove()
        z_axis = poses[i][:3, 2] * 25.0       # tool approach axis
        p = xyz[i]
        quiv[0] = ax.quiver(p[0], p[1], p[2], z_axis[0], z_axis[1], z_axis[2],
                            color="#C0392B", linewidth=2)
        return trail, tip

    anim = FuncAnimation(fig, update, frames=frames, interval=60, blit=False)
    out = os.path.join(OUT, "sweep.gif")
    anim.save(out, writer=PillowWriter(fps=18), dpi=70)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
