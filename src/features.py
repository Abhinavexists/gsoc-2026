"""features — Surface feature extraction (PCA normal, area, curvature, mean FPFH)."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA

from .config import FPFH_RADIUS_MULT


def extract_surface_features(surface: dict[str, Any],
                              fragment: dict[str, Any]) -> dict[str, Any]:
    """
    Compute descriptive features for a detected break surface.

    Returns dict with keys:
        normal         : np.ndarray (3,)   PCA-derived surface normal
        centroid       : np.ndarray (3,)
        area           : float             convex-hull approximation
        curvature_mean : float
        curvature_std  : float
        fpfh           : np.ndarray (33,)  mean FPFH descriptor
        n_points       : int
    """
    pts = surface["points"]
    n = len(pts)

    pca = PCA(n_components=3)
    pca.fit(pts)
    normal = pca.components_[-1]  # smallest variance direction = surface normal

    centroid = pts.mean(axis=0)

    # 2D hull: volume == area in scipy
    proj = pca.transform(pts)[:, :2]
    area = 0.0
    if n >= 4:
        try:
            hull = ConvexHull(proj)
            area = hull.volume
        except Exception:
            area = 0.0

    eigvals = pca.explained_variance_
    curvature_mean = float(eigvals[-1] / (eigvals.sum() + 1e-10))
    curvature_std  = float(np.std(eigvals))

    pcd = fragment["pcd"]
    voxel_size = fragment["voxel_size"]
    fpfh_radius = voxel_size * FPFH_RADIUS_MULT
    fpfh_all = o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=fpfh_radius, max_nn=100),
    )
    fpfh_data = np.asarray(fpfh_all.data).T  # (N, 33)
    surf_fpfh = fpfh_data[surface["indices"]].mean(axis=0)  # (33,)

    return dict(
        normal=normal,
        centroid=centroid,
        area=float(area),
        curvature_mean=curvature_mean,
        curvature_std=curvature_std,
        fpfh=surf_fpfh,
        n_points=n,
    )
