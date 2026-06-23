# Adaptive Surface Autonomy — a Titan-style robotics planning demo

A small, self-contained Python project that reproduces the **core loop of an
industrial surface-processing robot**: look at a real part, figure out where it
actually is, and automatically generate the tool path to process it — with **no
fixturing and no programming**.

It was built to map directly onto what Titan Robotics does: *adaptive autonomous
robotic systems that sand, grind, inspect, and coat 3D surfaces by scanning the
real part, aligning a CAD model to it, and auto-generating the toolpath.*

Everything runs on a normal laptop with three common libraries. One command
produces a printed engineering report and four figures.

---

## Why this exists (the problem in plain language)

Traditional factory robots are "dumb": an engineer hand-programs a fixed motion,
and the part must be clamped in *exactly* the same spot every time (a "hard
fixture"). Change the part, or place it slightly differently, and the program
breaks.

Titan's approach is **adaptive autonomy**: the robot *perceives* the actual part,
adapts to wherever it sits, and generates its own path. Three technical problems
sit at the center of that:

1. **Perception** — get a 3D scan of the real part.
2. **Registration** — line up the known CAD model with the scanned part, so the
   robot knows the part's true position and orientation. *This is what removes
   the need for hard fixturing.*
3. **Toolpath planning** — automatically lay down a path that covers the whole
   surface, keeping the tool perpendicular and at a fixed distance for uniform
   results. *This is what removes the need for programming.*

This project implements all three, plus quality metrics to prove the result.

---

## Quickstart

```bash
pip install -r requirements.txt
python run_demo.py
```

That prints a full report and writes four figures into `outputs/`.

Optional shareable clip (needs `pip install pillow`):

```bash
python animate.py        # -> outputs/sweep.gif
```

---

## What you get

**Console report** — registration accuracy, surface coverage, standoff
consistency, path length, and estimated cycle time.

**Figures** (`outputs/`):

| File | Shows |
|------|-------|
| `1_before_registration.png` | CAD model vs. scanned part, badly misaligned — the problem |
| `2_after_registration.png` | CAD snapped onto the real part by ICP — the fix |
| `3_toolpath.png` | The auto-generated coverage path + surface normals |
| `4_metrics.png` | ICP convergence and tool-standoff consistency |
| `sweep.gif` | (optional) the tool executing the path |

Sample run:

```
Final inlier RMSE:        1.74 mm
Rotation error vs truth:  3.3 deg
Translation error:        3.0 mm
Surface coverage:         99.8 %
Mean tool standoff:       24.8 mm  (target 25 mm)
Standoff std deviation:   0.31 mm
Estimated cycle time:     76 s
```

---

## How the pipeline works (stage by stage)

The whole thing is orchestrated by `run_demo.py`:

1. **PART** (`src/part.py`) — generates a curved panel that stands in for an
   aircraft skin / radome section. (Swap in a real STL/PLY later; nothing else
   changes.)
2. **SCAN** (`src/scan.py`) — fakes a realistic 3D scan: samples points, adds
   sensor noise, drops some points (occlusion), and places the part at a
   **random unknown pose**. That hidden pose is the ground truth registration
   must recover.
3. **REGISTER** (`src/registration.py`) — **ICP (Iterative Closest Point)**,
   written from scratch: repeatedly match each CAD point to its nearest scan
   point, solve for the best rigid alignment (SVD / Kabsch), and iterate until
   it converges. Outliers are trimmed so noise and missing data don't dominate.
4. **PLAN** (`src/toolpath.py`) — lays a back-and-forth (boustrophedon) raster
   over the part, snaps each point onto the real surface, estimates the surface
   normal, and builds a full 6-DOF tool pose: position offset along the normal
   by a fixed standoff, approach axis pointed into the surface, travel axis
   along the path.
5. **MEASURE** (`src/metrics.py`) — coverage %, standoff mean/spread,
   registration error vs. ground truth, path length, cycle-time estimate.
6. **VISUALIZE** (`src/visualize.py`) — saves the figures.

Supporting math lives in `src/geometry.py` (rigid transforms, random poses,
PCA-based surface normals).

---

## File guide

```
titan_surface_autonomy/
├── run_demo.py            # run this — end-to-end pipeline + report
├── animate.py            # optional: tool-sweep GIF for LinkedIn
├── requirements.txt
├── README.md
├── outputs/              # figures land here after you run
└── src/
    ├── part.py           # 1. nominal CAD part
    ├── scan.py           # 2. simulated real-world scan
    ├── registration.py   # 3. ICP: align CAD -> real part
    ├── toolpath.py       # 4. auto-generate surface toolpath
    ├── metrics.py        # 5. process-quality metrics
    ├── geometry.py       #    transforms + normal estimation
    └── visualize.py      # 6. figures
```

---

## How to talk about it (interview cheat-sheet)

- **One sentence:** "I built a minimal version of the scan → register → plan
  loop behind adaptive surface-processing robots: it aligns a CAD model to a
  noisy, arbitrarily-posed scan with ICP, then auto-generates a normal-aligned,
  constant-standoff coverage toolpath — no fixturing, no programming."
- **Why registration matters:** it's what lets the robot work on a part that
  isn't precisely fixtured — the single biggest cost/flexibility win over
  traditional automation.
- **Why normals + standoff matter:** keeping the tool perpendicular at a fixed
  distance is what produces *uniform* sanding pressure / coating thickness /
  inspection standoff — i.e. consistency and quality.
- **What the metrics prove:** ~0.3 mm standoff spread and ~100% coverage are the
  quantities a manufacturing customer actually buys.

## What's deliberately simplified (and how I'd extend it)

Naming the limits shows you understand the real system:

- **ICP from scratch, point-to-point.** Production would use **point-to-plane
  ICP** and a **global init (RANSAC + FPFH)** for large displacements — via
  **Open3D** or **PCL**. The from-scratch version here makes the math explicit.
- **Point cloud as the "surface."** A real system reconstructs a mesh (e.g.
  Poisson) and ray-casts toolpaths onto it; I snap to nearest scan points.
- **No collision / reachability / singularity checks.** Real planning adds robot
  kinematics, joint limits, and collision avoidance (MoveIt / cuRobo / custom).
- **Geometry only — no execution.** Natural next step: stream the poses to a
  **NVIDIA Isaac Sim** cell with a UR/Fanuc arm and watch the TCP follow the
  surface (I have Isaac Sim experience and can add this).
- **In-plane rotation is weakly constrained on near-flat parts** — a real and
  instructive ICP behavior; curved/feature-rich parts register more tightly.

---

*Built as a focused demonstration of the planning-and-autonomy problems behind
adaptive industrial surface robotics.*
