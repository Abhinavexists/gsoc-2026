"""metrics — PLY export and JSON metrics serialisation."""

from __future__ import annotations

import json

import numpy as np
import open3d as o3d

from .config import RESULTS_DIR


def save_reconstruction_ply(assembled: list[dict]) -> None:
    """Merge all assembled fragments into a single PLY file."""
    merged = o3d.geometry.PointCloud()
    for item in assembled:
        merged += item["pcd_world"]
    out = RESULTS_DIR / "reconstruction.ply"
    o3d.io.write_point_cloud(str(out), merged)
    print(f"  Saved PLY: {out} ({len(merged.points):,} points)")


def save_metrics(
    fragments: list[dict],
    matches: list[dict],
    all_surfaces: dict[str, list[dict]],
    assembly_log: list[str],
    elapsed_total: float,
) -> None:
    """Serialise all metrics to results/metrics.json."""
    frag_stats = []
    for f in fragments:
        surfs = all_surfaces.get(f["fid"], [])
        frag_stats.append({
            "fid": f["fid"],
            "raw_vertices": f["raw_count"],
            "processed_vertices": len(f["pts"]),
            "voxel_size": float(f["voxel_size"]),
            "n_break_surfaces_detected": len(surfs),
        })

    match_stats = [
        {
            "pair": f"{m['fid_a']} ↔ {m['fid_b']}",
            "ransac_fitness": float(m["fitness"]),
            "ransac_rmse": float(m["rmse"]),
            "icp_fitness": float(m["icp_fitness"]),
            "icp_rmse": float(m["icp_rmse"]),
            "success": bool(m["success"]),
        }
        for m in matches
    ]

    successful = [m for m in matches if m["success"]]
    metrics = {
        "pipeline": "HealingStones Fragment Reconstruction",
        "stela": "NAR_ST_43B (Naranjo Stela 43B)",
        "n_fragments_processed": len(fragments),
        "n_pairs_evaluated": len(matches),
        "n_successful_pairs": len(successful),
        "mean_icp_fitness_successful": (
            float(np.mean([m["icp_fitness"] for m in successful]))
            if successful else 0.0
        ),
        "mean_icp_rmse_successful": (
            float(np.mean([m["icp_rmse"] for m in successful]))
            if successful else 0.0
        ),
        "total_elapsed_seconds": round(elapsed_total, 2),
        "fragments": frag_stats,
        "pairwise_matches": match_stats,
        "assembly_log": assembly_log,
    }

    out = RESULTS_DIR / "metrics.json"
    with open(out, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"  Saved: {out}")
