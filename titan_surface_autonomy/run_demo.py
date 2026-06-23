"""
run_demo.py
-----------
End-to-end demo of an adaptive surface-autonomy pipeline, modeled on the core
loop of an industrial surface-processing robot:

    1. PART      load the nominal CAD model of the part.
    2. SCAN      simulate a real 3D scan -- noisy, and at an unknown pose
                 (no hard fixturing).
    3. REGISTER  use ICP to align the CAD to the scanned part, recovering where
                 the part actually is.
    4. PLAN      auto-generate a surface-following coverage toolpath with the
                 tool held perpendicular at a fixed standoff (no programming).
    5. MEASURE   report coverage, standoff consistency, registration accuracy,
                 and an estimated cycle time.
    6. VISUALIZE save figures to outputs/.

Run:  python run_demo.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from part import make_panel
from scan import simulate_scan
from registration import register_icp
from toolpath import plan_toolpath, path_polyline
from geometry import apply_transform, estimate_normals
import metrics
import visualize

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)

# ----- tunable process parameters (what an operator would set) -------------
STANDOFF = 25.0        # tool distance off surface (mm)
STEPOVER = 12.0        # spacing between passes (mm)
POINT_SPACING = 6.0    # waypoint spacing along a pass (mm)
TOOL_RADIUS = 15.0     # tool effective footprint radius (mm)
FEED_MM_S = 80.0       # process feed rate (mm/s)


def section(title):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def main():
    section("1-2. PART + SCAN")
    cad = make_panel()
    print(f"Nominal CAD model:        {len(cad):5d} points")

    scan, T_true = simulate_scan(cad, noise_mm=0.4, dropout=0.10,
                                 max_angle_deg=12.0, max_trans_mm=50.0)
    print(f"Simulated scan:           {len(scan):5d} points "
          f"(noisy, occluded, at unknown pose)")

    section("3. REGISTER  (align CAD -> real part with ICP)")
    T_est, rmse, history = register_icp(cad, scan)
    rot_err, trans_err = metrics.registration_error(T_est, T_true)
    print(f"ICP iterations:           {len(history)}")
    print(f"Final inlier RMSE:        {rmse:6.3f} mm")
    print(f"Rotation error vs truth:  {rot_err:6.3f} deg")
    print(f"Translation error:        {trans_err:6.3f} mm")

    # Bring the CAD into the scan/world frame using the estimated transform.
    cad_aligned = apply_transform(T_est, cad)

    section("4. PLAN  (auto-generate surface toolpath)")
    # Plan on the registered surface (use the real scan points as the surface).
    surf_normals = estimate_normals(scan)
    poses, contacts, contact_normals = plan_toolpath(
        scan, stepover=STEPOVER, point_spacing=POINT_SPACING,
        standoff=STANDOFF, normals=surf_normals)
    tool_xyz = path_polyline(poses)
    print(f"Generated waypoints:      {len(poses)}")
    print(f"Passes:                   "
          f"{int(np.ceil((scan[:,1].max()-scan[:,1].min())/STEPOVER))+1}")

    section("5. MEASURE  (process quality)")
    cov = metrics.coverage_fraction(scan, contacts, TOOL_RADIUS)
    mean_d, std_d, max_e = metrics.standoff_stats(scan, tool_xyz, STANDOFF)
    length, seconds = metrics.cycle_estimate(tool_xyz, FEED_MM_S)
    print(f"Surface coverage:         {cov*100:5.1f} %  (tool radius {TOOL_RADIUS:.0f} mm)")
    print(f"Mean tool standoff:       {mean_d:6.2f} mm  (target {STANDOFF:.0f} mm)")
    print(f"Standoff std deviation:   {std_d:6.3f} mm  (lower = more consistent)")
    print(f"Worst standoff error:     {max_e:6.3f} mm")
    print(f"Path length:              {length/1000:6.2f} m")
    print(f"Estimated cycle time:     {seconds:6.1f} s  @ {FEED_MM_S:.0f} mm/s")

    section("6. VISUALIZE  (saving figures to outputs/)")
    visualize.plot_registration(cad, scan,
        "BEFORE registration: CAD vs scanned part (unknown pose)",
        os.path.join(OUT, "1_before_registration.png"))
    visualize.plot_registration(cad_aligned, scan,
        "AFTER registration: CAD aligned to the real part",
        os.path.join(OUT, "2_after_registration.png"))
    visualize.plot_toolpath(scan, contacts, contact_normals, tool_xyz,
        os.path.join(OUT, "3_toolpath.png"))
    from scipy.spatial import cKDTree
    d, _ = cKDTree(scan).query(tool_xyz)
    visualize.plot_metrics(history, d, STANDOFF,
        os.path.join(OUT, "4_metrics.png"))
    print("Saved: 1_before_registration.png, 2_after_registration.png,")
    print("       3_toolpath.png, 4_metrics.png")

    section("DONE")
    print("This pipeline mirrors Titan's loop: scan the real part, register the")
    print("CAD to it (adaptive, no fixturing), then auto-plan a normal-aligned")
    print("surface toolpath (no programming) -- with quality metrics to prove it.")


if __name__ == "__main__":
    main()
