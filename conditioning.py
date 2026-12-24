"""Positive-click Gaussian conditioning used by Prompt2Seg inference."""
import math
import numpy as np


def build_positive_condition(points, height, width, sigma_small=8.0, sigma_large=16.0):
    """Return [1,3,H,W] float32 maps: [small, large, small] in [-1,1].

    Points are integer (x, y) coordinates in the original image. Gaussian maps
    from multiple points are combined by pixel-wise maximum, matching the
    existing 3c_hs condition encoder for sparse point masks.
    """
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    if not all(math.isfinite(s) and s > 0 for s in (sigma_small, sigma_large)):
        raise ValueError("Prompt sigmas must be finite and positive")
    points = list(points)
    if not points:
        raise ValueError("At least one positive point is required")
    ys, xs = np.ogrid[:height, :width]
    small = np.zeros((height, width), dtype=np.float32)
    large = np.zeros_like(small)
    for x, y in points:
        if int(x) != x or int(y) != y or not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"Point {(x, y)} must be integer coordinates inside {width}x{height}")
        distance = (xs.astype(np.float32) - x) ** 2 + (ys.astype(np.float32) - y) ** 2
        small = np.maximum(small, np.exp(-distance / (2 * sigma_small ** 2)))
        large = np.maximum(large, np.exp(-distance / (2 * sigma_large ** 2)))
    return (np.stack([small, large, small], axis=0)[None] * 2 - 1).astype(np.float32)
