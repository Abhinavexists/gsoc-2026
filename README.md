# HealingStones — 3D Fragment Reconstruction Pipeline

> **GSoC 2026 Evaluation Task** | [HumanAI Foundation](https://humanai.foundation/) | [Healing Stones Project](https://humanai.foundation/gsoc/projects/2026/project_HealingStones.html)
>
> **Author:** Abhinav Kumar Singh ([@Abhinavexists](https://github.com/Abhinavexists))

Fully automated pipeline that takes randomly-oriented 3D scans of broken Mayan stone fragments and assembles them back into the original monument — no manual intervention, no GUI, just one command. Built as part of my GSoC 2026 application for the HealingStones project at HumanAI Foundation.

**What it does:** Loads PLY point clouds of Stela #43 fragments from Naranjo, Guatemala, detects fracture surfaces, computes geometric features, finds the best pairwise alignments, and assembles everything into a single coherent reconstruction.

**Results:** 7 fragments processed in ~13 seconds. 14 out of 21 pairwise matches successful. Mean ICP fitness of 0.71.

---

## Quick Start

### 1. Get the data

Download the PLY fragment files from CERNBox (3.6 GB total, 17 files):

**3D Fragments (PLY):** [https://cernbox.cern.ch/s/hQO24HxuKi6VeQo](https://cernbox.cern.ch/s/hQO24HxuKi6VeQo)

**2D Fragment Images (alternative):** [https://cernbox.cern.ch/s/kOdhPJxQrMzGdTN](https://cernbox.cern.ch/s/kOdhPJxQrMzGdTN)

Place the `.ply` files in the `data/` directory:

```bash
ls data/
# NAR_ST_43B_FR_02_F_01_R_01.ply
# NAR_ST_43B_FR_10_F_01_R_01.ply
# NAR_ST_43B_FR_12_F_01_R_01.ply
# ...
```

You don't need all 17 files. The pipeline works with however many you have — even 2 fragments will produce a pairwise alignment. The smaller files (FR_12 through FR_16, under 10 MB each) are the fastest to work with.

### 2. Install and run

```bash
# Install dependencies (requires Python 3.12)
uv sync

# Run the full pipeline
uv run python reconstruct.py
```

Everything outputs to `results/`. Total runtime: ~13 seconds on 7 fragments.

---

## What problem is this solving?

Stela #43 is a carved limestone monument from the ancient Maya city of Naranjo in Guatemala. It was ritually broken in antiquity, further fragmented by centuries of weathering, and its pieces are now scattered across collections. Physically reassembling it is impractical — but we have 3D scans.

The challenge: each fragment was scanned independently, so they're all in different coordinate frames with random orientations. There's no shared reference point. Some fragments are tiny (16K vertices), others are massive (13M vertices). The stone is weathered, so fracture surfaces aren't clean — they've been eroded over centuries.

This pipeline takes those raw scans and figures out how they fit together, automatically.

---

## How the pipeline works

![Pipeline](results/pipeline.png)

---

## Results

### Metrics

| Metric | Value |
|---|---|
| Fragments processed | 7 |
| Pairwise pairs evaluated | 21 |
| Successful matches (fitness > 0.05) | 14 |
| Mean ICP fitness | 0.71 |
| Mean ICP RMSE (mm) | 2.88 |
| Total runtime | ~13 seconds |

### Assembly order

FR_16 was selected as the base fragment (highest aggregate fitness sum across all neighbors). The spanning tree:

```text
Base: FR_16 (fitness sum = 4.57)
  FR_16 → FR_02  (fitness 1.000)
  FR_16 → FR_15  (fitness 0.898)
  FR_15 → FR_14  (fitness 0.807)
  FR_02 → FR_10  (fitness 0.802)
  FR_10 → FR_12  (fitness 0.833)
  FR_16 → FR_13  (fitness 0.719)
```

### Visualizations

**All 7 fragments (XY projection):**

![Fragment Overview](results/fragment_overview.png)

**Detected break surfaces** — blue/orange regions are curvature-based fracture face detections, clustered via DBSCAN:

![Break Surfaces](results/break_surfaces.png)

**Top 6 pairwise matches** — each panel shows two fragments ICP-aligned on top of each other, with fitness and RMSE scores:

![Pairwise Matches](results/pairwise_matches.png)

**Assembled reconstruction** — all 7 fragments placed in a shared coordinate frame, color-coded by fragment:

![Reconstruction](results/reconstruction.png)

**Data augmentation demo** — original fragment vs. 4 augmentation strategies applied:

![Augmentation](results/augmentation_demo.png)

---

## Project structure

```text
evaluation_test/
├── reconstruct.py           Main pipeline orchestrator (196 lines)
├── src/
│   ├── config.py            Constants, thresholds, file paths
│   ├── preprocessing.py     PLY loading, downsampling, normal estimation
│   ├── break_detection.py   Curvature estimation + DBSCAN clustering
│   ├── features.py          FPFH descriptors, PCA normals, area, curvature
│   ├── matching.py          RANSAC global registration + ICP refinement
│   ├── assembly.py          Greedy spanning-tree assembly
│   ├── augmentation.py      SO(3) rotation, noise, dropout transforms
│   ├── visualization.py     All matplotlib figure generation
│   └── metrics.py           JSON metrics export + PLY output
├── data/                    PLY fragment files (gitignored, download from CERNBox)
├── results/                 Pipeline outputs (figures, metrics, reconstruction PLY)
├── pyproject.toml           Dependencies managed via uv
└── README.md
```

---

## Fragment inventory

The dataset contains 17 PLY files totaling 3.6 GB. Fragment sizes range from 16K to 13M vertices. The pipeline automatically downsamples large fragments to keep processing fast.

| Fragment | Raw vertices | After downsampling | Voxel size (mm) |
|---|---|---|---|
| FR_15 | 16,327 | 16,327 | 0.80 |
| FR_13 | 61,311 | 4,352 | 1.09 |
| FR_14 | 65,056 | 3,616 | 1.19 |
| FR_12 | 155,260 | 4,674 | 1.57 |
| FR_16 | 195,698 | 4,883 | 1.76 |
| FR_10 | 3,990,451 | 6,870 | 6.57 |
| FR_02 | 12,950,276 | 6,274 | 12.66 |

---

## Data augmentation

The pipeline includes 4 augmentation strategies for training data preparation. These are demonstrated on FR_15 in `results/augmentation_demo.png` and implemented in `src/augmentation.py`.

| Augmentation | What it does | Why it matters |
|---|---|---|
| SO(3) rotation | Uniformly random 3D rotation via QR decomposition | Fragments have unknown orientations — models must be rotation-invariant |
| Translation | Random displacement from N(0, sigma) | Fragments are centered differently across scans |
| Gaussian noise | Per-point isotropic noise, sigma = 0.5% of bbox diagonal | Simulates 3D scanner measurement error |
| Point dropout | Random subsampling to 75% of points | Simulates erosion and missing material on weathered stone |

---

## Design decisions

**Why geometry-based break detection instead of color thresholds?** The PLY files contain natural photogrammetry texture — actual stone color from the scans, not synthetic blue/green/red annotations. Break surfaces are detected as regions of locally-minimal curvature (flat fracture planes), since fracture faces on limestone tend to be flatter than the carved relief surfaces. The color-threshold path is kept as a fallback for datasets with expert-annotated color coding.

**Why FPFH + RANSAC + ICP?** FPFH (Fast Point Feature Histograms) gives 33-dimensional rotation-invariant local shape descriptors — meaning we can match fragments without knowing their relative orientation first. RANSAC finds a coarse alignment from feature correspondences, then ICP (point-to-plane) refines to sub-voxel accuracy. This is a proven stack for point cloud registration.

**Why greedy spanning-tree assembly?** With N fragments there are N(N-1)/2 pairwise registrations. The assembly graph treats ICP fitness as edge weights and builds a spanning tree greedily — starting from the most-connected fragment and attaching the best match at each step. This is simple and fast. The GSoC proposal improves on this with rotation averaging for globally consistent positions.

**Why headless rendering?** The pipeline must be fully automated with no display dependency. All visualizations use Matplotlib 2D projections saved to PNG files, so it runs on servers, CI, and headless environments.

---

## What this pipeline does NOT do (yet)

This is the geometric baseline. The limitations are exactly what my [GSoC 2026 proposal](https://humanai.foundation/gsoc/projects/2026/project_HealingStones.html) addresses:

- **No learned features** — FPFH is hand-crafted; a PointNet++ encoder could learn more discriminative representations
- **No learned similarity** — ICP fitness is a heuristic; a Siamese network could learn to distinguish true matches from false positives
- **Greedy assembly** — order-dependent and accumulates errors; rotation averaging would find globally optimal positions
- **No synthetic data** — with only 17 fragments, deep learning would overfit; synthetic fracture generation from the Breaking Bad dataset would provide thousands of training examples

These are the exact problems I propose to solve during GSoC 2026.

---

## Dependencies

```text
open3d >= 0.19.0
numpy
scipy
scikit-learn
matplotlib
```

Requires Python 3.12 (Open3D constraint). Managed via [uv](https://docs.astral.sh/uv/) with `pyproject.toml`.

---

## License

MIT
