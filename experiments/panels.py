"""Render the observation and restoration at the paper's display settings."""
import argparse
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from scipy.ndimage import convolve


# Inverse registration of Fig. 3, from output pixel centers to source columns/rows.
HEBEI_MATRIX = np.array([[.4096147828309847, .00002615454967258273, 1.203476148612709],
                         [.000030450604925647763, .4096129518126942, 144.94005854042433]],
                        dtype=np.float32)
HEBEI_LIMITS = ((-16.495832195282, 3.30601770401004), (-12.839043788909912, 3.1958748054504404))


def stretch(db, limits):
    low, high = limits
    if not high > low:
        raise ValueError("Degenerate intensity range.")
    return np.clip(np.rint(255. * (db - low) / (high - low)), 0, 255).astype(np.uint8)


def fill_display(image, valid):
    """Fill only missing display pixels. Preserve all measurement masks."""
    kernel = np.ones((3, 3), dtype=np.float32)
    support = convolve(valid.astype(np.float32), kernel, mode="constant")
    total = convolve(np.where(valid, image, 0.), kernel, mode="constant")
    filled = np.full_like(image, np.median(image[valid]), dtype=np.float32)
    np.divide(total, support, out=filled, where=support > 0)
    return np.where(valid, image, filled)


def panels(figure, image, estimate, valid):
    pair = (image, estimate)
    if not valid.any() or any(not np.isfinite(a[valid]).all() or (a[valid] <= 0).any() for a in pair):
        raise ValueError("Expected positive linear intensities at all valid pixels.")
    if figure == "s5":
        limits = np.percentile(10. * np.log10(image[valid]), (1, 99))
        return [stretch(10. * np.log10(fill_display(a, valid)), limits) for a in pair]
    if figure != "3" or image.shape != (512, 512) or not valid.all():
        raise ValueError("Fig. 3 uses the full 512 x 512 valid Hebei scene.")
    y, x = np.mgrid[:892, :1053].astype(np.float32)
    col, row = (np.rint(a * x + b * y + c).astype(int) for a, b, c in HEBEI_MATRIX)
    return [stretch((10. * np.log10(a.astype(np.float64))).astype(np.float32), limits)[row, col]
            for a, limits in zip(pair, HEBEI_LIMITS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("3", "s5"))
    parser.add_argument("restored", type=Path, help="Single-band linear output from apply.py")
    parser.add_argument("destination", type=Path, help="New output folder")
    args = parser.parse_args()
    name = "urbansar_hebei_vv.tif" if args.figure == "3" else "air_shanghai_vv.tif"
    path = Path(__file__).resolve().parents[1] / "examples" / name
    with rasterio.open(path) as src, rasterio.open(args.restored) as dst:
        if (dst.count != 1 or src.shape != dst.shape or src.crs != dst.crs
                or src.transform != dst.transform):
            parser.error("The output grid must match the example.")
        image, estimate = src.read(1), dst.read(1)
        valid = (src.read_masks(1) > 0) & np.isfinite(image) & (image > 0)
        if np.any(dst.read_masks(1)[valid] == 0):
            parser.error("Restoration masks valid observations.")
    result = panels(args.figure, image, estimate, valid)
    args.destination.mkdir(parents=True, exist_ok=False)
    for title, panel in zip(("observation", "d4gig"), result):
        Image.fromarray(panel).save(args.destination / (title + ".png"))


if __name__ == "__main__":
    main()
