"""
toolpath.py
-----------
Automatically generates a surface-following toolpath -- "no programming."

This is the autonomy/planning payoff. Given the part surface (with normals),
we lay down a back-and-forth (boustrophedon) raster that covers the whole part,
snap each raster point onto the actual surface, and build a full 6-DOF tool
pose at each point:

  * position  = surface point + standoff * normal   (hover the tool off the
                surface at a fixed distance -- uniform sanding pressure / spray
                distance / inspection standoff)
  * orientation = tool's approach axis aligned to -normal (point straight into
                the surface), with the tool's "forward" axis along the path.

The output is a list of 4x4 tool poses the robot would execute. No operator
writes any motion code -- the path comes straight from the geometry. That is
exactly the "upload a model, the system generates the path" idea.
"""

import numpy as np
from scipy.spatial import cKDTree
from geometry import estimate_normals, make_transform


def _orthonormal_frame(approach, forward_hint):
    """
    Build a right-handed tool frame.
      z-axis  = approach direction (tool points this way -- into the surface)
      x-axis  = travel/forward direction (projected to be perpendicular to z)
      y-axis  = z cross x
    Returns a 3x3 rotation (columns are x, y, z axes).
    """
    z = approach / (np.linalg.norm(approach) + 1e-12)
    x = forward_hint - np.dot(forward_hint, z) * z
    nx = np.linalg.norm(x)
    if nx < 1e-9:                      # forward parallel to z: pick any perp
        x = np.array([1.0, 0.0, 0.0]) - z[0] * z
        nx = np.linalg.norm(x)
    x /= nx
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def plan_toolpath(surface_points, stepover=12.0, point_spacing=6.0,
                  standoff=25.0, normals=None):
    """
    Plan a boustrophedon coverage path over `surface_points`.

    Parameters
    ----------
    stepover      : spacing between adjacent passes (mm). Smaller = more overlap.
    point_spacing : spacing between waypoints along a pass (mm).
    standoff      : tool distance off the surface (mm).

    Returns
    -------
    poses    : list of 4x4 tool poses (in the same frame as surface_points).
    contacts : (P,3) the surface contact point under each pose.
    contact_normals : (P,3) surface normal at each contact.
    """
    if normals is None:
        normals = estimate_normals(surface_points)

    tree = cKDTree(surface_points)

    # Raster grid over the part's bounding box (in this frame's X-Y).
    xmin, ymin = surface_points[:, 0].min(), surface_points[:, 1].min()
    xmax, ymax = surface_points[:, 0].max(), surface_points[:, 1].max()
    y_lines = np.arange(ymin, ymax + 1e-6, stepover)

    poses, contacts, cnormals = [], [], []

    for li, y in enumerate(y_lines):
        xs = np.arange(xmin, xmax + 1e-6, point_spacing)
        if li % 2 == 1:                # snake: alternate direction each pass
            xs = xs[::-1]
        forward = np.array([1.0, 0.0, 0.0]) * (1 if li % 2 == 0 else -1)

        for x in xs:
            # Snap this raster point onto the real surface (nearest scanned pt).
            _, idx = tree.query([x, y, 0.0])  # z ignored: nearest in 3D anyway
            sp = surface_points[idx]
            n = normals[idx]

            tool_pos = sp + standoff * n              # hover off the surface
            R = _orthonormal_frame(-n, forward)       # approach = -normal
            poses.append(make_transform(R, tool_pos))
            contacts.append(sp)
            cnormals.append(n)

    return poses, np.array(contacts), np.array(cnormals)


def path_polyline(poses):
    """Extract just the tool-tip positions as an (P,3) array (for plotting)."""
    return np.array([T[:3, 3] for T in poses])
