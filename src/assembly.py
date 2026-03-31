"""assembly — Greedy spanning-tree global assembly of matched fragments."""

from __future__ import annotations

from typing import Any

import numpy as np
import open3d as o3d


def assemble_fragments(
    fragments: list[dict], matches: list[dict]
) -> tuple[list[dict], list[str]]:
    """
    Greedy spanning-tree assembly.

    - Build adjacency graph weighted by icp_fitness.
    - Choose base fragment = highest total fitness sum with neighbours.
    - BFS/greedy: attach next-best unplaced fragment iteratively.
    - Accumulate transformations (world = base frame).

    Returns:
        assembled    : list of dicts {fid, pcd_world, transform}
        assembly_log : list of strings describing each step
    """
    n = len(fragments)
    log: list[str] = []

    fitness_matrix = np.zeros((n, n))
    transform_matrix: dict[tuple[int, int], np.ndarray] = {}
    for m in matches:
        if m["success"]:
            i, j = m["idx_a"], m["idx_b"]
            fitness_matrix[i, j] = m["icp_fitness"]
            fitness_matrix[j, i] = m["icp_fitness"]
            transform_matrix[(i, j)] = m["transform"]
            transform_matrix[(j, i)] = np.linalg.inv(m["transform"])

    fitness_sums = fitness_matrix.sum(axis=1)
    base_idx = int(np.argmax(fitness_sums))
    base_fid = fragments[base_idx]["fid"]
    log.append(f"Base fragment: {base_fid} (fitness sum={fitness_sums[base_idx]:.3f})")

    placed = {base_idx}
    world_transforms: dict[int, np.ndarray] = {base_idx: np.eye(4)}
    assembly_order = [base_idx]

    while len(placed) < n:
        best_fitness = -1.0
        best_placed = -1
        best_unplaced = -1
        for pi in placed:
            for ui in range(n):
                if ui in placed:
                    continue
                f = fitness_matrix[pi, ui]
                if f > best_fitness:
                    best_fitness = f
                    best_placed = pi
                    best_unplaced = ui

        if best_unplaced == -1 or best_fitness < 1e-6:
            # No valid match; attach remaining with identity (best we can do)
            for ui in range(n):
                if ui not in placed:
                    world_transforms[ui] = np.eye(4)
                    placed.add(ui)
                    assembly_order.append(ui)
                    log.append(
                        f"  {fragments[ui]['fid']}: no valid match → placed at origin"
                    )
            break

        # world_unplaced = world_placed @ T(placed → unplaced)
        T_rel = transform_matrix.get((best_placed, best_unplaced), np.eye(4))
        world_transforms[best_unplaced] = world_transforms[best_placed] @ T_rel
        placed.add(best_unplaced)
        assembly_order.append(best_unplaced)
        log.append(
            f"  Placed {fragments[best_unplaced]['fid']} "
            f"via {fragments[best_placed]['fid']} "
            f"(fitness={best_fitness:.3f})"
        )

    assembled = []
    for idx in range(n):
        T = world_transforms[idx]
        pcd_copy = o3d.geometry.PointCloud(fragments[idx]["pcd"])
        pcd_copy.transform(T)
        assembled.append(dict(
            fid=fragments[idx]["fid"],
            pcd_world=pcd_copy,
            transform=T,
        ))

    return assembled, log
