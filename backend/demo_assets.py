"""Generate synthetic coastal rip-current scenes for quick testing & demos."""

from __future__ import annotations

import cv2
import numpy as np


def generate_synthetic_rip_scene(width: int = 860, height: int = 520) -> np.ndarray:
    """Create a realistic-looking synthetic beach image with a central rip channel."""
    rng = np.random.default_rng(42)
    img = np.zeros((height, width, 3), dtype=np.float32)

    # Vertical ocean gradient (deep offshore blue -> turquoise surf -> sandy shore)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Base deep sea (BGR)
    img[..., 0] = 165 - y * 40   # B
    img[..., 1] = 115 + y * 35   # G
    img[..., 2] = 28 + y * 18    # R

    # Subtle water texture ripples
    ripple = (
        np.sin(y * 75.0 + np.sin(x * 16.0) * 1.4) * 7.0
        + rng.normal(0, 2.8, (height, width))
    )
    img += ripple[..., None]

    # Sandy beach shoreline at the bottom (y > 0.78)
    shore_curve = 0.79 + 0.025 * np.sin(x * 7.5 + 0.6)
    sand_mask = (y > shore_curve).astype(np.float32)
    sand_mask = cv2.GaussianBlur(sand_mask, (15, 15), 0)
    sand_color = np.array([135.0, 185.0, 215.0], dtype=np.float32)  # warm sand BGR
    img = img * (1.0 - sand_mask[..., None]) + sand_color * sand_mask[..., None]

    # Breaking whitewater foam bands on left and right sandbars (with a GAP at center x ~ 0.46..0.56!)
    foam = np.zeros((height, width), dtype=np.float32)
    for band_y, thickness in [(0.42, 0.028), (0.55, 0.032), (0.68, 0.036)]:
        wave_line = band_y + 0.012 * np.sin(x * 18.0 + band_y * 10.0)
        band = np.exp(-((y - wave_line) ** 2) / (2.0 * (thickness ** 2)))
        # Carve out a clear rip current channel gap around x = 0.50
        rip_gap = 1.0 - 0.92 * np.exp(-((x - 0.50) ** 2) / (2.0 * (0.068 ** 2)))
        foam = np.maximum(foam, band * rip_gap)

    # Add turbulent noise to breaking foam
    foam_noise = np.clip(0.75 + rng.normal(0, 0.18, (height, width)), 0.0, 1.0)
    foam = np.clip(foam * foam_noise, 0.0, 0.96)
    foam = cv2.GaussianBlur(foam, (9, 7), 0)
    white = np.array([242.0, 245.0, 248.0], dtype=np.float32)
    img = img * (1.0 - foam[..., None]) + white * foam[..., None]

    # Darken the rip-current neck slightly and add subtle seaward turbid sediment plume
    neck_mask = (
        np.exp(-((x - 0.50) ** 2) / (2.0 * (0.058 ** 2)))
        * np.clip((y - 0.24) / 0.14, 0.0, 1.0)
        * np.clip((0.76 - y) / 0.08, 0.0, 1.0)
    )
    img[..., 0] = img[..., 0] * (1.0 - 0.30 * neck_mask)
    img[..., 1] = img[..., 1] * (1.0 - 0.18 * neck_mask) + 18.0 * neck_mask
    img[..., 2] = img[..., 2] * (1.0 - 0.08 * neck_mask) + 26.0 * neck_mask

    # Horizon sky band at very top
    sky_mask = np.clip((0.15 - y) / 0.04, 0.0, 1.0)
    sky_col = np.array([228.0, 200.0, 165.0], dtype=np.float32)
    img = img * (1.0 - sky_mask[..., None]) + sky_col * sky_mask[..., None]

    return np.clip(img, 0, 255).astype(np.uint8)
