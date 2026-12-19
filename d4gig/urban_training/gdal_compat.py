"""Read UrbanSAR GeoTIFFs with GDAL, or fall back to rasterio."""

import os
from types import SimpleNamespace
import warnings


requested = os.environ.get("PCNET_RASTER_BACKEND", "auto").strip().lower()
if requested not in ("auto", "gdal", "rasterio"):
    raise ValueError("PCNET_RASTER_BACKEND must be auto, gdal or rasterio")

gdal = None
if requested != "rasterio":
    try:
        from osgeo import gdal
    except (ImportError, OSError):
        if requested == "gdal":
            raise

if gdal is None:
    import rasterio
    from rasterio.enums import MaskFlags
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.windows import Window

    class Band:
        def __init__(self, dataset, index, *, mask=False):
            self.dataset = dataset
            self.index = index
            self.mask = mask

        def ReadAsArray(self, x=0, y=0, width=None, height=None):
            window = Window(x, y, self.dataset.width - x if width is None else width,
                            self.dataset.height - y if height is None else height)
            read = self.dataset.read_masks if self.mask else self.dataset.read
            return read(self.index, window=window)

        def GetNoDataValue(self):
            return self.dataset.nodatavals[self.index - 1]

        def GetMaskFlags(self):
            return int(MaskFlags.all_valid in self.dataset.mask_flag_enums[self.index - 1])

        def GetMaskBand(self):
            return Band(self.dataset, self.index, mask=True)

    class Raster:
        def __init__(self, path):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
                self.dataset = rasterio.open(path)
            self.RasterXSize = self.dataset.width
            self.RasterYSize = self.dataset.height
            self.RasterCount = self.dataset.count

        def GetRasterBand(self, index):
            return Band(self.dataset, index)

    def open_raster(path, _access):
        return Raster(path)

    gdal = SimpleNamespace(
        Open=open_raster,
        UseExceptions=lambda: None,
        GA_ReadOnly=0,
        GMF_ALL_VALID=1,
    )
