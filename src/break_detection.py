"""break_detection — Per-point curvature estimation and break-surface clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN

from .config import (
    COLOR_BLUE_THRESH,
    COLOR_GREEN_THRESH,
    COLOR_RED_THRESH,
    DBSCAN_EPS_MULT,
    DBSCAN_MIN_SAMPLES,
    FLAT_FRACTION,
)


def _curvature_estimate(pcd: o3d.geometry.PointCloud, radius: float) -> np.ndarray:
    """
    Estimate per-point curvature as the smallest eigenvalue ratio of the
    local covariance matrix.

    Returns array (N,) in [0, 1]; smaller = flatter.
    """
    pts = np.asarray(pcd.points)
    tree = o3d.geometry.KDTreeFlann(pcd)
    N = len(pts)
    curvature = np.zeros(N, dtype=np.float32)

    for i in range(N):
        _, idx, _ = tree.search_radius_vector_3d(pts[i], radius)
        if len(idx) < 4:
            curvature[i] = 0.0
            continue
        neighbours = pts[np.array(idx)]
        cov = np.cov(neighbours.T)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.clip(eigvals, 0, None)
        s = eigvals.sum()
        # Smallest eigenvalue ratio = surface flatness
        curvature[i] = eigvals[0] / (s + 1e-10)

    return curvature


def detect_break_surfaces(fragment: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Detect break-surface point clusters on a fragment.

    Strategy (geometric, works on natural photogrammetry colors):
      1. Compute per-point curvature.
      2. Select points in the lowest FLAT_FRACTION of curvature (flat regions).
      3. Also attempt color-based detection (blue / green / red) as supplement.
      4. Cluster with DBSCAN to separate individual break faces.

    Returns list of surface dicts with keys:
        points   : np.ndarray (M, 3)
        colors   : np.ndarray (M, 3) or None
        indices  : np.ndarray (M,) indices into fragment pts
        label    : str  e.g. "geom_0", "color_blue"
    """
    pcd = fragment["pcd"]
    pts = fragment["pts"]
    colors = fragment["colors"]
    voxel_size = fragment["voxel_size"]

    surfaces: list[dict[str, Any]] = []

    curv_radius = voxel_size * 4.0
    if len(pts) > 15000:
        idx_sub = np.random.choice(len(pts), 15000, replace=False)
        sub_pcd = pcd.select_by_index(idx_sub.tolist())
        sub_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=curv_radius, max_nn=30)
        )
        curvature_sub = _curvature_estimate(sub_pcd, curv_radius)
        flat_thresh = np.percentile(curvature_sub, FLAT_FRACTION * 100)
        flat_mask_sub = curvature_sub < flat_thresh
        flat_indices_sub = idx_sub[flat_mask_sub]
        flat_pts = pts[flat_indices_sub]
    else:
        curvature = _curvature_estimate(pcd, curv_radius)
        flat_thresh = np.percentile(curvature, FLAT_FRACTION * 100)
        flat_mask = curvature < flat_thresh
        flat_indices_sub = np.where(flat_mask)[0]
        flat_pts = pts[flat_indices_sub]

    if len(flat_pts) >= DBSCAN_MIN_SAMPLES:
        eps = voxel_size * DBSCAN_EPS_MULT
        db = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=-1).fit(flat_pts)
        for lbl in np.unique(db.labels_):
            if lbl == -1:
                continue
            cluster_mask = db.labels_ == lbl
            cidx = flat_indices_sub[cluster_mask]
            if len(cidx) < 20:
                continue
            surfaces.append(dict(
                points=pts[cidx],
                colors=colors[cidx] if colors is not None else None,
                indices=cidx,
                label=f"geom_{lbl}",
            ))

    if colors is not None:
        color_defs = {
            "blue":  COLOR_BLUE_THRESH,
            "green": COLOR_GREEN_THRESH,
            "red":   COLOR_RED_THRESH,
        }
        for color_name, thresh in color_defs.items():
            mask = (
                (colors[:, 0] >= thresh["r"][0]) & (colors[:, 0] <= thresh["r"][1]) &
                (colors[:, 1] >= thresh["g"][0]) & (colors[:, 1] <= thresh["g"][1]) &
                (colors[:, 2] >= thresh["b"][0]) & (colors[:, 2] <= thresh["b"][1])
            )
            cidx = np.where(mask)[0]
            if len(cidx) < DBSCAN_MIN_SAMPLES:
                continue
            db = DBSCAN(
                eps=voxel_size * DBSCAN_EPS_MULT,
                min_samples=DBSCAN_MIN_SAMPLES,
                n_jobs=-1,
            ).fit(pts[cidx])
            for lbl in np.unique(db.labels_):
                if lbl == -1:
                    continue
                sub_cidx = cidx[db.labels_ == lbl]
                if len(sub_cidx) < 10:
                    continue
                surfaces.append(dict(
                    points=pts[sub_cidx],
                    colors=colors[sub_cidx],
                    indices=sub_cidx,
                    label=f"color_{color_name}_{lbl}",
                ))

    return surfaces
