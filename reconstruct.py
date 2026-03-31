"""
reconstruct.py — Automated 3D Fragment Reconstruction Pipeline
Mayan Stela NAR_ST_43B (Naranjo Stela 43B), HealingStones / HumanAI Foundation GSoC 2026

Pipeline stages:
  1. Data loading & preprocessing (downsample, normalise, estimate normals)
  2. Break-surface detection (geometry-based: low-curvature flat facets)
  3. Feature extraction (FPFH descriptors, PCA normals, curvature statistics)
  4. Pairwise matching (RANSAC global + ICP refinement)
  5. Global assembly (greedy spanning-tree traversal)
  6. Data augmentation demonstration (SO3, translation, noise, dropout)
  7. Metrics & visualisations saved to results/
"""

from __future__ import annotations

import time
import traceback
import warnings

import numpy as np

from src.config import DATA_DIR, FRAGMENT_FILES, RESULTS_DIR
from src.preprocessing import load_and_preprocess
from src.break_detection import detect_break_surfaces
from src.features import extract_surface_features
from src.matching import run_pairwise_matching
from src.assembly import assemble_fragments
from src.visualization import (
    save_fragment_overview,
    save_break_surfaces,
    save_pairwise_matches,
    save_reconstruction,
    save_augmentation_demo,
)
from src.metrics import save_reconstruction_ply, save_metrics

warnings.filterwarnings("ignore")


def main() -> None:
    t_start = time.time()
    print("=" * 60)
    print("HealingStones — Fragment Reconstruction Pipeline")
    print("Naranjo Stela 43B  (NAR_ST_43B)")
    print("=" * 60)

    # Stage 1: Load & preprocess
    print("\n[1/8] Loading & preprocessing fragments …")
    fragments: list[dict] = []
    for fname in FRAGMENT_FILES:
        fpath = DATA_DIR / fname
        if not fpath.exists():
            print(f"  SKIP {fname} — file not found")
            continue
        try:
            frag = load_and_preprocess(fpath)
            if frag is not None:
                fragments.append(frag)
        except MemoryError:
            print(f"  SKIP {fname} — MemoryError")
        except Exception as exc:
            print(f"  SKIP {fname} — {exc}")
            traceback.print_exc()

    if not fragments:
        print("ERROR: No fragments loaded. Aborting.")
        return

    print(f"\n  Loaded {len(fragments)} fragments successfully.")

    # Stage 2: Break-surface detection
    print("\n[2/8] Detecting break surfaces …")
    all_surfaces: dict[str, list[dict]] = {}
    for frag in fragments:
        print(f"  {frag['fid']} …", end=" ", flush=True)
        t0 = time.time()
        try:
            surfs = detect_break_surfaces(frag)
            all_surfaces[frag["fid"]] = surfs
            print(f"{len(surfs)} surfaces [{time.time()-t0:.1f}s]")
        except Exception as exc:
            print(f"FAILED: {exc}")
            all_surfaces[frag["fid"]] = []

    # Stage 3: Feature extraction
    print("\n[3/8] Extracting surface features …")
    all_features: dict[str, list[dict]] = {}
    for frag in fragments:
        surfs = all_surfaces.get(frag["fid"], [])
        feats = []
        for surf in surfs[:5]:
            try:
                feat = extract_surface_features(surf, frag)
                feats.append(feat)
            except Exception as exc:
                print(f"    Feature extraction failed for {frag['fid']}: {exc}")
        all_features[frag["fid"]] = feats
        print(f"  {frag['fid']}: {len(feats)} surface features extracted")

    # Stage 4: Pairwise matching
    print("\n[4/8] Pairwise matching …")
    matches: list[dict] = []
    try:
        matches = run_pairwise_matching(fragments)
    except Exception as exc:
        print(f"  Pairwise matching failed: {exc}")
        traceback.print_exc()

    # Stage 5: Global assembly
    print("\n[5/8] Assembling reconstruction …")
    assembled: list[dict] = []
    assembly_log: list[str] = []
    try:
        assembled, assembly_log = assemble_fragments(fragments, matches)
        print("\n  Assembly log:")
        for line in assembly_log:
            print(f"    {line}")
    except Exception as exc:
        print(f"  Assembly failed: {exc}")
        traceback.print_exc()
        for frag in fragments:
            assembled.append(dict(
                fid=frag["fid"],
                pcd_world=frag["pcd"],
                transform=np.eye(4),
            ))
        assembly_log = ["Assembly failed — fragments placed at origin"]

    # Stage 6: Augmentation demo
    print("\n[6/8] Demonstrating data augmentations …")
    demo_frag = fragments[0]

    # Stage 7: Visualisations
    print("\n[7/8] Generating visualisations …")
    try:
        save_fragment_overview(fragments)
    except Exception as exc:
        print(f"  fragment_overview failed: {exc}")

    try:
        save_break_surfaces(fragments, all_surfaces)
    except Exception as exc:
        print(f"  break_surfaces failed: {exc}")

    try:
        save_pairwise_matches(fragments, matches)
    except Exception as exc:
        print(f"  pairwise_matches failed: {exc}")

    try:
        save_reconstruction(assembled)
    except Exception as exc:
        print(f"  reconstruction.png failed: {exc}")

    try:
        save_augmentation_demo(demo_frag)
    except Exception as exc:
        print(f"  augmentation_demo failed: {exc}")

    # Stage 8: Save outputs
    print("\n[8/8] Saving outputs …")
    try:
        save_reconstruction_ply(assembled)
    except Exception as exc:
        print(f"  PLY save failed: {exc}")

    elapsed_total = time.time() - t_start
    try:
        save_metrics(fragments, matches, all_surfaces, assembly_log, elapsed_total)
    except Exception as exc:
        print(f"  metrics.json failed: {exc}")

    successful_matches = [m for m in matches if m["success"]]
    print("\n" + "=" * 60)
    print("RECONSTRUCTION SUMMARY")
    print("=" * 60)
    print(f"  Fragments processed  : {len(fragments)}")
    print(f"  Break surfaces found : {sum(len(v) for v in all_surfaces.values())}")
    print(f"  Pairwise pairs tested: {len(matches)}")
    print(f"  Successful matches   : {len(successful_matches)}")
    if successful_matches:
        mean_fit = np.mean([m["icp_fitness"] for m in successful_matches])
        mean_rms = np.mean([m["icp_rmse"]    for m in successful_matches])
        print(f"  Mean ICP fitness     : {mean_fit:.4f}")
        print(f"  Mean ICP RMSE        : {mean_rms:.4f}")
    print(f"  Total elapsed        : {elapsed_total:.1f}s")
    print("\nOutputs:")
    for f in sorted(RESULTS_DIR.iterdir()):
        size = f.stat().st_size
        print(f"  {f}  ({size:,} bytes)")
    print("=" * 60)


if __name__ == "__main__":
    main()
