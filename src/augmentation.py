"""augmentation — SO(3) rotation, translation, Gaussian noise, and point dropout augmentations."""

from __future__ import annotations

from typing import Any

import numpy as np


def random_so3_rotation(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a uniformly-random SO(3) rotation."""
    # QR decomposition of random normal matrix gives uniform SO(3) sampling
    M = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(M)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return (Q @ pts.T).T


def random_translation(pts: np.ndarray, rng: np.random.Generator,
                        scale: float = 5.0) -> np.ndarray:
    """Apply a random translation sampled from N(0, scale)."""
    t = rng.normal(0, scale, size=3)
    return pts + t


def gaussian_noise(pts: np.ndarray, rng: np.random.Generator,
                   sigma: float | None = None) -> np.ndarray:
    """Add isotropic Gaussian noise; default sigma = 0.5% of bounding-box diagonal."""
    if sigma is None:
        diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        sigma = diag * 0.005
    return pts + rng.normal(0, sigma, size=pts.shape)


def point_dropout(pts: np.ndarray, rng: np.random.Generator,
                  keep_fraction: float = 0.75) -> np.ndarray:
    """Randomly drop (1 - keep_fraction) of points."""
    k = max(1, int(len(pts) * keep_fraction))
    idx = rng.choice(len(pts), k, replace=False)
    return pts[idx]


def demonstrate_augmentations(
    fragment: dict[str, Any], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Return dict of augmented point arrays for visualisation."""
    pts = fragment["pts"].copy()
    return {
        "original":           pts,
        "SO3 rotation":       random_so3_rotation(pts, rng),
        "translation":        random_translation(pts, rng, scale=10.0),
        "gaussian noise":     gaussian_noise(pts, rng),
        "point dropout 75%":  point_dropout(pts, rng, keep_fraction=0.75),
    }
