"""visualization — 2D scatter helpers and all save_* figure generation functions."""

from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless — no display required
import matplotlib.pyplot as plt

import numpy as np

from .augmentation import demonstrate_augmentations
from .config import RESULTS_DIR


def project_xy(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) arrays for a top-down projection."""
    return pts[:, 0], pts[:, 1]


def scatter_pcd(ax: plt.Axes, pts: np.ndarray, colors: np.ndarray | None = None,
                title: str | None = None, alpha: float = 0.3, s: float = 0.5,
                max_pts: int = 8000) -> None:
    """Plot a 2D projection of a point cloud onto ax."""
    if len(pts) > max_pts:
        idx = np.random.choice(len(pts), max_pts, replace=False)
        pts = pts[idx]
        if colors is not None:
            colors = colors[idx]
    x, y = project_xy(pts)
    c = colors if colors is not None else "steelblue"
    ax.scatter(x, y, c=c, s=s, alpha=alpha, linewidths=0)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def save_fragment_overview(fragments: list[dict]) -> None:
    """Save side-by-side 2D projections of all fragments."""
    n = len(fragments)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes_flat = np.array(axes).flatten()

    for i, frag in enumerate(fragments):
        ax = axes_flat[i]
        pts = frag["pts"]
        colors = frag["colors"]
        c = np.clip(colors, 0, 1) if colors is not None else None
        scatter_pcd(ax, pts, colors=c, title=frag["fid"], alpha=0.5)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Fragment Overview — NAR_ST_43B", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = RESULTS_DIR / "fragment_overview.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def save_break_surfaces(fragments: list[dict],
                        all_surfaces: dict[str, list[dict]]) -> None:
    """Visualise detected break surfaces overlaid on each fragment."""
    n = len(fragments)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes_flat = np.array(axes).flatten()

    surface_palette = plt.cm.tab10(np.linspace(0, 1, 10))

    for i, frag in enumerate(fragments):
        ax = axes_flat[i]
        pts = frag["pts"]
        idx_bg = np.random.choice(len(pts), min(3000, len(pts)), replace=False)
        ax.scatter(pts[idx_bg, 0], pts[idx_bg, 1],
                   c="lightgrey", s=0.3, alpha=0.3, linewidths=0)

        surfs = all_surfaces.get(frag["fid"], [])
        for k, surf in enumerate(surfs[:8]):
            sp = surf["points"]
            color = surface_palette[k % 10]
            ax.scatter(sp[:, 0], sp[:, 1],
                       c=[color], s=1.0, alpha=0.8, linewidths=0)

        ax.set_aspect("equal")
        ax.set_title(f"{frag['fid']} ({len(surfs)} surfaces)", fontsize=8)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Detected Break Surfaces", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = RESULTS_DIR / "break_surfaces.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def save_pairwise_matches(fragments: list[dict], matches: list[dict]) -> None:
    """Visualise the top-N pairwise matches (RANSAC-aligned projections)."""
    top_matches = [m for m in matches if m["success"]][:6]
    if not top_matches:
        top_matches = matches[:6]

    n = len(top_matches)
    if n == 0:
        print("  No matches to visualise")
        return

    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    fid_to_frag = {f["fid"]: f for f in fragments}

    for k, m in enumerate(top_matches):
        ax = axes_flat[k]
        fa = fid_to_frag[m["fid_a"]]
        fb = fid_to_frag[m["fid_b"]]

        pts_a = fa["pts"].copy()
        T = m["transform"]
        R, t = T[:3, :3], T[:3, 3]
        pts_a_transformed = (R @ pts_a.T).T + t

        scatter_pcd(ax, pts_a_transformed, title=None, alpha=0.4, s=0.5)
        scatter_pcd(ax, fb["pts"], title=None, alpha=0.4, s=0.5)

        ax.set_title(
            f"{m['fid_a']} ↔ {m['fid_b']}\n"
            f"fitness={m['icp_fitness']:.3f} rmse={m['icp_rmse']:.2f}",
            fontsize=7,
        )

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Top Pairwise Matches (ICP-aligned)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = RESULTS_DIR / "pairwise_matches.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def save_reconstruction(assembled: list[dict]) -> None:
    """2D top-down projection of the assembled reconstruction."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    palette = plt.cm.Set2(np.linspace(0, 1, len(assembled)))

    for i, item in enumerate(assembled):
        pcd = item["pcd_world"]
        pts = np.asarray(pcd.points)
        idx = np.random.choice(len(pts), min(5000, len(pts)), replace=False)
        pts_s = pts[idx]
        ax.scatter(pts_s[:, 0], pts_s[:, 1],
                   c=[palette[i]], s=0.8, alpha=0.5, linewidths=0,
                   label=item["fid"])

    ax.set_aspect("equal")
    ax.legend(markerscale=8, loc="upper right", fontsize=8)
    ax.set_title("Assembled Reconstruction — NAR_ST_43B\n(top-down XY projection)",
                 fontsize=12, fontweight="bold")
    ax.axis("off")

    out = RESULTS_DIR / "reconstruction.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def save_augmentation_demo(fragment: dict[str, Any]) -> None:
    """Show original vs. each augmentation side by side."""
    rng = np.random.default_rng(42)
    augmented = demonstrate_augmentations(fragment, rng)

    n = len(augmented)
    fig, axes = plt.subplots(1, n, figsize=(n * 3, 3.5))

    for ax, (label, pts) in zip(axes, augmented.items()):
        idx = np.random.choice(len(pts), min(4000, len(pts)), replace=False)
        s = pts[idx]
        ax.scatter(s[:, 0], s[:, 1], s=0.5, alpha=0.4, c="steelblue", linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=8)
        ax.axis("off")

    fig.suptitle(f"Data Augmentation Demo — {fragment['fid']}",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = RESULTS_DIR / "augmentation_demo.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
