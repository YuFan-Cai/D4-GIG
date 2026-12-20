"""Read only the selected dB bands. No labels or auxiliary maps are required."""

from hashlib import sha256
from typing import NamedTuple

import numpy as np
import rasterio
from rasterio.windows import Window


class Scene(NamedTuple):
    name: str
    path: str
    band: int
    digest: str  # SHA-256 of the 512 x 512 dB band, row-major little-endian float32


SCENES = (
    Scene("Iran_post_vv", "urban_sar_floods/01_NF/SAR/20190329_Iran_ID_16_10_SAR.tif", 8,
          "af5ef7da112b7ff5ebdeb2294e4a5c19e66ddd826ccfb388bdedff2b042c39df"),
    Scene("Japan_post_vv", "urban_sar_floods/01_NF/SAR/20191012_Japan_ID_17_29_SAR.tif", 8,
          "d1d102862493b2e05719f88aad9f3a49b01259a777b22fd140471edae08e96e1"),
    Scene("Lumberton_post_vv", "urban_sar_floods/01_NF/SAR/20161011_Lumberton_ID_8_11_SAR.tif", 8,
          "6f15c79cd451f66b22db12b055a88baa0b663676e5d3c825d37b36fae5b24df6"),
    Scene("Niger_post_vv", "urban_sar_floods/01_NF/SAR/20221013_Niger_ID_7_3_SAR.tif", 8,
          "c0a4fdc1a38abf5e24428f9f026f9ab38dc2304bfdd7029f677117588e261330"),
    Scene("NovaKakhovka_post_vv", "testset/SAR/20230609_NovaKakhovka_ID_10_8_SAR.tif", 8,
          "fc85b0bcce6248fd792e26d2a6714104f4d2e0f6c1f1c1fb0f459d5b9ddd8713"),
    Scene("Sydney_post_vh", "urban_sar_floods/02_FO/SAR/20220705_Sydney_ID_10_28_SAR.tif", 7,
          "ca43309bdede680a489209ae4d05fe5a6f0c361839a9af841b1ebd1bf27b75cf"),
    Scene("Coraki_post_vh", "urban_sar_floods/01_NF/SAR/20220302_Coraki_Australia_ID_12_6_SAR.tif", 7,
          "9f06b72a11b5de7d920657d2a3d39f0bded62a687fbe35043b53834830571bdd"),
    Scene("PortMacquarie_post_vh", "urban_sar_floods/02_FO/SAR/20210319_PortMacquarie_ID_15_9_SAR.tif", 7,
          "cace1c4843511df1ef7d6c4d89bc8bde091f34bb1a81ea85b4bc39a9ad81e402"),
    Scene("Canada_post_vh", "urban_sar_floods/01_NF/SAR/20190502_Canada_ID_10_29_SAR.tif", 7,
          "a259495f9dd32be93d19443b0a1b8288bfe5174db325053480e47852427c85d6"),
    Scene("Beira_post_vh", "urban_sar_floods/01_NF/SAR/20190320_Beira_ID_9_5_SAR.tif", 7,
          "644ab62def0e69666570085affc987c7e98770fe67ee5bc606a74d6ead8344b5"),
)


def observation(root, scene):
    path = root / scene.path
    window = None
    if not path.is_file() and scene.name == "NovaKakhovka_post_vv":
        path = root / "testset/Temp/20230609_NovaKakhovka_SAR.tif"
        window = Window(col_off=8 * 512, row_off=10 * 512, width=512, height=512)
    with rasterio.open(path) as src:
        db = src.read(scene.band, window=window, masked=True, out_dtype="float32")
        grid = (src.crs, src.window_transform(window) if window else src.transform)
    if db.shape != (512, 512) or np.ma.getmaskarray(db).any() or not np.isfinite(db).all():
        raise ValueError(f"{scene.name} requires a fully supported 512 x 512 dB band")
    if sha256(db.data.astype("<f4", copy=False).tobytes()).hexdigest() != scene.digest:
        raise ValueError(f"{scene.name} band {scene.band} differs from the paper input")
    return np.power(10.0, db.data.astype(np.float64) / 10.0).astype(np.float32), grid


def external_estimate(path, grid):
    with rasterio.open(path) as src:
        if src.count != 1 or src.shape != (512, 512) or src.dtypes[0].startswith("complex"):
            raise ValueError(f"Expected one 512 x 512 real intensity band in {path}")
        if src.crs != grid[0] or not src.transform.almost_equals(grid[1], precision=1e-12):
            raise ValueError(f"Estimate does not match the observation grid in {path}")
        return src.read(1, masked=True, out_dtype="float32").filled(np.nan)
