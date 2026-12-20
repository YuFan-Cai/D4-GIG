"""Four Python diagnostics for the central 480 x 480 pixels of each scene."""

import numpy as np
from scipy.special import gammainc


def crop(image):
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (512, 512):
        raise ValueError("Run the estimator on a full 512 x 512 tile")
    center = image[16:496, 16:496]
    if not (np.isfinite(center) & (center > 0)).all():
        raise ValueError("All central 480 x 480 intensity values must be finite and positive")
    return center


def gamma_ks(ratio):
    """Two-sided KS distance to Gamma(shape=4, rate=4), without fitting."""
    x = np.sort(ratio.ravel().astype(np.float64))
    cdf = gammainc(4, 4 * x)
    difference = np.arange(1, x.size + 1) / x.size - cdf
    return float(max(difference.max(), 1 / x.size - difference.min()))


def ris_percent(ratio):
    """Signed relative change of co-occurrence homogeneity, in percent."""
    low, high = ratio.min(), ratio.max()
    if high == low:
        return 0.0
    levels = np.minimum((8 * (ratio - low) / (high - low)).astype(np.int32), 7)
    horizontal = (8 * levels[:, :-1] + levels[:, 1:]).ravel()
    vertical = (8 * levels[:-1, :] + levels[1:, :]).ravel()
    counts = np.bincount(np.concatenate((horizontal, vertical)), minlength=64).reshape(8, 8)
    joint = (counts + counts.T) / (2 * counts.sum())
    marginal = joint.sum(axis=1)
    distance = np.subtract.outer(np.arange(8), np.arange(8))
    kernel = 1 / (1 + distance**2)
    reference = np.sum(kernel * np.outer(marginal, marginal))
    return float(100 * (np.sum(kernel * joint) - reference) / reference)


def checker_percent(image):
    """Ratio of pooled checkerboard energy to pooled centered log energy."""
    h, w = image.shape
    blocks = np.log(image.astype(np.float64)).reshape(h // 32, 32, w // 32, 32)
    centered = blocks - blocks.mean(axis=(1, 3), keepdims=True)
    parity = 1 - 2 * (np.indices((32, 32)).sum(axis=0) % 2)
    projections = (centered * parity[None, :, None, :]).mean(axis=(1, 3))
    total = (centered**2).mean(axis=(1, 3)).sum()
    return float(100 * (projections**2).sum() / total) if total else 0.0


def texture_windows(observed):
    """Return (row, column, target CV) within the scoring crop, from input alone."""
    windows = []
    for y in range(0, observed.shape[0], 60):
        for x in range(0, observed.shape[1], 60):
            patch = observed[y:y + 60, x:x + 60].astype(np.float64)
            mu = patch.mean()
            cv2 = (patch.var() / mu**2 - 0.25) / 1.25
            if not 0.15**2 <= cv2 <= 0.8**2:
                continue
            quadrants = patch.reshape(2, 30, 2, 30).transpose(0, 2, 1, 3).reshape(4, 30, 30)
            means = quadrants.mean(axis=(1, 2))
            cvs = quadrants.std(axis=(1, 2)) / means
            if np.ptp(means) <= 0.2 * mu and np.ptp(cvs) <= 0.3 * cvs.mean():
                windows.append((y, x, float(np.sqrt(cv2))))
    return windows


def texture_errors(estimate, windows):
    errors = []
    for y, x, target in windows:
        patch = estimate[y:y + 60, x:x + 60].astype(np.float64)
        errors.append(float(abs(patch.std() / patch.mean() - target) / target))
    return errors
