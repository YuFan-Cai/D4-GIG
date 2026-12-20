"""UrbanSARFloods post-event intensity inputs to Table III."""

import numpy as np
import rasterio


# Filenames are relative to the UrbanSARFloods raw dataset directory.
WINDOWS = (
    ("single", "urban_sar_floods/01_NF/SAR/20160419_Houston_ID_15_3_SAR.tif"),
    ("single", "urban_sar_floods/01_NF/SAR/20220705_Sydney_ID_11_17_SAR.tif"),
    ("single", "urban_sar_floods/01_NF/SAR/20161011_Lumberton_ID_13_18_SAR.tif"),
    ("mixed", "testset/SAR/20230609_NovaKakhovka_ID_16_41_SAR.tif"),
    ("mixed", "urban_sar_floods/03_FU/SAR/20170830_Houston_ID_18_29_SAR.tif"),
    ("mixed", "testset/SAR/20210727_Weihui_ID_13_13_SAR.tif"),
)
DIAGNOSTICS = (
    "urban_sar_floods/01_NF/SAR/20160419_Houston_ID_10_10_SAR.tif",
    "urban_sar_floods/01_NF/SAR/20180508_Somalia_ID_10_10_SAR.tif",
    "urban_sar_floods/02_FO/SAR/20230805_Hebei_2_ID_8_12_SAR.tif",
)
BANDS = {"VV": 8, "VH": 7}


def read_image(path, polarization, *, diagnostic=False):
    # Preserve the mixed conversion precision of the original histogram inputs.
    double = diagnostic or polarization == "VH" or "Weihui" in path.name
    band = BANDS[polarization]
    with rasterio.open(path) as source:
        if source.shape != (512, 512) or source.count < 8:
            raise ValueError(f"Expected a 512 × 512 multiband SAR tile at {path.name}.")
        db = source.read(band).astype(np.float64 if double else np.float32)
        valid = np.isfinite(db) & (source.read_masks(band) != 0)
        nodata = source.nodatavals[band - 1]
        if nodata is not None:
            valid &= db != nodata
    with np.errstate(over="ignore", invalid="ignore"):
        image = (10. ** (db / 10.)).astype(np.float32)
    valid &= np.isfinite(image) & (image > 0)
    return np.where(valid, image, np.nan), valid


def centers(valid):
    """Select the same flat pixel indices for every method on this window."""
    if valid.shape != (512, 512) or not valid[5:507, 5:507].all():
        raise ValueError("Expected a complete central 502 × 502 region.")
    rng = np.random.default_rng(20261031)
    chosen = np.sort(rng.choice(np.flatnonzero(valid), 4096, replace=False))
    row, col = np.divmod(chosen, 512)
    selected = chosen[(row >= 5) & (row < 507) & (col >= 5) & (col < 507)]
    if len(selected) != 3939:
        raise ValueError("Expected 3,939 centers. Check the source tile and validity mask.")
    return selected
