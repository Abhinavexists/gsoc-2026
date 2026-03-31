"""matching — FPFH computation, geometric/FPFH similarity, RANSAC+ICP pairwise matching."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d

from .config import (
    FPFH_RADIUS_MULT,
    ICP_DISTANCE_MULT,
    MIN_MATCH_FITNESS,
    RANSAC_DISTANCE_MULT,
)


def _prepare_fpfh(fragment: dict[str, Any]) -> o3d.pipelines.registration.Feature:
    """Compute full FPFH feature set for a fragment."""
    pcd = fragment["pcd"]
    voxel_size = fragment["voxel_size"]
    fpfh_radius = voxel_size * FPFH_RADIUS_MULT
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=fpfh_radius, max_nn=100),
    )


def _geometric_similarity(feat_a: dict, feat_b: dict) -> float:
    """
    Heuristic geometric compatibility score in [0, 1] between two surfaces.
    Complementary surfaces should have anti-parallel normals, similar area and curvature.
    """
    normal_score = max(0.0, -float(np.dot(feat_a["normal"], feat_b["normal"])))

    area_a, area_b = feat_a["area"] + 1e-6, feat_b["area"] + 1e-6
    area_ratio = min(area_a, area_b) / max(area_a, area_b)

    curv_diff = abs(feat_a["curvature_mean"] - feat_b["curvature_mean"])
    curv_score = max(0.0, 1.0 - curv_diff * 20.0)

    return (normal_score * 0.4 + area_ratio * 0.4 + curv_score * 0.2)


def _fpfh_similarity(fpfh_a: np.ndarray, fpfh_b: np.ndarray) -> float:
    """Cosine similarity between two mean FPFH vectors."""
    denom = (np.linalg.norm(fpfh_a) * np.linalg.norm(fpfh_b)) + 1e-10
    return float(np.dot(fpfh_a, fpfh_b) / denom)


def match_pair(
    frag_a: dict[str, Any],
    frag_b: dict[str, Any],
    fpfh_a: o3d.pipelines.registration.Feature,
    fpfh_b: o3d.pipelines.registration.Feature,
) -> dict[str, Any]:
    """
    Attempt RANSAC global registration followed by ICP refinement.

    Returns dict with keys:
        fitness     : float   (0–1, RANSAC)
        rmse        : float
        icp_fitness : float
        icp_rmse    : float
        transform   : np.ndarray (4, 4) — transformation A → B
        success     : bool
    """
    pcd_a = frag_a["pcd"]
    pcd_b = frag_b["pcd"]
    vs = max(frag_a["voxel_size"], frag_b["voxel_size"])

    ransac_dist = vs * RANSAC_DISTANCE_MULT
    icp_dist    = vs * ICP_DISTANCE_MULT

    try:
        result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            pcd_a, pcd_b, fpfh_a, fpfh_b,
            mutual_filter=True,
            max_correspondence_distance=ransac_dist,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=4,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(ransac_dist),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
        )
    except Exception as exc:
        return dict(fitness=0.0, rmse=999.0, icp_fitness=0.0,
                    icp_rmse=999.0, transform=np.eye(4), success=False,
                    error=str(exc))

    fitness_ransac = result_ransac.fitness
    rmse_ransac    = result_ransac.inlier_rmse

    result_icp = o3d.pipelines.registration.registration_icp(
        pcd_a, pcd_b,
        max_correspondence_distance=icp_dist,
        init=result_ransac.transformation,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
    )

    success = result_icp.fitness >= MIN_MATCH_FITNESS

    return dict(
        fitness=float(fitness_ransac),
        rmse=float(rmse_ransac),
        icp_fitness=float(result_icp.fitness),
        icp_rmse=float(result_icp.inlier_rmse),
        transform=result_icp.transformation,
        success=success,
    )


def run_pairwise_matching(fragments: list[dict]) -> list[dict]:
    """
    Compute pairwise RANSAC+ICP matches for all fragment pairs.
    Returns list of match result dicts, sorted by icp_fitness descending.
    """
    n = len(fragments)
    print(f"\n  Computing FPFH features for {n} fragments …")
    fpfh_list = []
    for frag in fragments:
        fpfh_list.append(_prepare_fpfh(frag))
        print(f"    {frag['fid']} FPFH done")

    print(f"  Running pairwise matching ({n*(n-1)//2} pairs) …")
    matches = []
    for i in range(n):
        for j in range(i + 1, n):
            fa, fb = fragments[i], fragments[j]
            result = match_pair(fa, fb, fpfh_list[i], fpfh_list[j])
            result["fid_a"] = fa["fid"]
            result["fid_b"] = fb["fid"]
            result["idx_a"] = i
            result["idx_b"] = j
            status = "OK" if result["success"] else "low"
            print(f"    {fa['fid']} ↔ {fb['fid']}: "
                  f"fitness={result['icp_fitness']:.3f} "
                  f"rmse={result['icp_rmse']:.3f} [{status}]")
            matches.append(result)

    matches.sort(key=lambda m: m["icp_fitness"], reverse=True)
    return matches
