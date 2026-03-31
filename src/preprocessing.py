"""preprocessing — Fragment loading, downsampling, centering, and normal estimation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from .config import (
    MAX_POINTS,
    NORMAL_RADIUS_MULT,
    VOXEL_SIZE,
)


def fragment_id(filepath: str | Path) -> str:
    """Return human-readable fragment label, e.g. FR_12."""
    name = Path(filepath).stem
    parts = name.split("_")
    for i, p in enumerate(parts):
        if p == "FR" and i + 1 < len(parts):
            return f"FR_{parts[i+1]}"
    return name[:8]


def load_and_preprocess(filepath: Path) -> dict[str, Any] | None:
    """
    Load a PLY file, downsample if needed, center to origin, estimate normals.

    Returns a dict with keys:
        pcd       : downsampled o3d.geometry.PointCloud (with normals)
        pts       : np.ndarray  (N, 3) float64
        colors    : np.ndarray  (N, 3) float64  or None
        voxel_size: float  used for this fragment
        fid       : str    human-readable ID
        filepath  : Path
        raw_count : int    original vertex count
    """
    fid = fragment_id(filepath)
    print(f"  Loading {fid} …", end=" ", flush=True)
    t0 = time.time()

    try:
        pcd = o3d.io.read_point_cloud(str(filepath))
    except Exception as exc:
        print(f"FAILED to read: {exc}")
        return None

    raw_count = len(pcd.points)
    print(f"{raw_count:,} verts", end=" ", flush=True)

    voxel_size = VOXEL_SIZE
    if raw_count > MAX_POINTS:
        pts_raw = np.asarray(pcd.points)
        vol = np.prod(pts_raw.max(0) - pts_raw.min(0) + 1e-6)
        target_density = MAX_POINTS / (vol + 1e-6)
        voxel_size = max(VOXEL_SIZE, (1.0 / target_density) ** (1 / 3))

        pcd = pcd.voxel_down_sample(voxel_size)
        n_after = len(pcd.points)

        while n_after > MAX_POINTS * 1.2:
            voxel_size *= 1.5
            pcd = o3d.io.read_point_cloud(str(filepath))
            pcd = pcd.voxel_down_sample(voxel_size)
            n_after = len(pcd.points)

        print(f"→ {len(pcd.points):,} after voxel({voxel_size:.2f})", end=" ", flush=True)

    pts = np.asarray(pcd.points).copy()
    centroid = pts.mean(axis=0)
    pts -= centroid
    pcd.points = o3d.utility.Vector3dVector(pts)

    normal_radius = voxel_size * NORMAL_RADIUS_MULT
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(k=15)

    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    elapsed = time.time() - t0
    print(f"[{elapsed:.1f}s]")

    return dict(
        pcd=pcd,
        pts=np.asarray(pcd.points),
        colors=colors,
        voxel_size=voxel_size,
        fid=fid,
        filepath=filepath,
        raw_count=raw_count,
    )
