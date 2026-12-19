"""UrbanSARFloods readers and deterministic training data loaders."""

import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from .gdal_compat import gdal


CHANNEL_NAMES = ("pre_vh", "pre_vv", "post_vh", "post_vv")
gdal.UseExceptions()


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def append_history(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        output.flush()


def resolve_data_root(override):
    """Accept the Raw directory or its parent."""
    candidate = Path(override).expanduser().resolve()
    for root in (candidate, candidate / "Raw", candidate.parent):
        if all((root / name).is_file() for name in (
            "urban_sar_floods/Train_dataset.txt", "urban_sar_floods/Valid_dataset.txt",
            "testset/Test_dataset.txt",
        )):
            return root
    raise FileNotFoundError(f"Missing the UrbanSARFloods Train, Valid or Test list under {candidate}.")


def read_file_list(list_path, root):
    paths = []
    with open(list_path, encoding="utf-8-sig") as source:
        for line in source:
            relative = line.strip().replace("\\", "/")
            if not relative:
                continue
            while relative.startswith("../"):
                relative = relative[3:]
            paths.append(str(Path(root) / relative))
    return paths


def load_region_paths(data_root):
    """Preserve the original merged Train + Valid + Test list experiment scope.

    Validation drawn from this pool is an optimization monitor. It is not an
    independently held-out assessment of generalization.
    """
    data_root = Path(data_root)
    paths = read_file_list(data_root / "urban_sar_floods" / "Train_dataset.txt",
                           data_root / "urban_sar_floods")
    paths += read_file_list(data_root / "urban_sar_floods" / "Valid_dataset.txt",
                            data_root / "urban_sar_floods")
    paths += read_file_list(data_root / "testset" / "Test_dataset.txt",
                            data_root / "testset")
    if not paths:
        raise ValueError("No SAR regions in the data lists")
    return paths


class dataReader(Dataset):
    """Read one random channel per region, or four deterministic channels.

    UrbanSARFloods bands 5--8 are dB and converted to positive linear intensity.
    Tuple inputs retain the original paired-image VV/VH band convention.
    Returned items are (SAR [1,H,W], invalid mask, region path, channel index).
    """
    def __init__(self, file_list_, augment=False, channel_mode="random"):
        if channel_mode not in ("random", "all"):
            raise ValueError("channel_mode must be 'random' or 'all'")
        self.paths = list(file_list_)
        self.augment = bool(augment)
        self.channel_mode = channel_mode

    def __len__(self):
        return len(self.paths) * (4 if self.channel_mode == "all" else 1)

    def __getitem__(self, idx):
        if self.channel_mode == "all":
            region_idx, channel_idx = divmod(idx, 4)
        else:
            region_idx, channel_idx = idx, int(np.random.randint(4))
        item = self.paths[region_idx]
        if isinstance(item, tuple):
            post_path, pre_path = item
            file_path = str(post_path)
            read_path = pre_path if channel_idx < 2 else post_path
            band_idx = 2 if channel_idx % 2 == 0 else 1
            is_db = False
        else:
            file_path = str(item)
            read_path, band_idx, is_db = item, 5 + channel_idx, True
        dataset = gdal.Open(str(read_path), gdal.GA_ReadOnly)
        if dataset is None or dataset.RasterCount < band_idx:
            raise ValueError("Missing band {}: {}".format(band_idx, read_path))
        try:
            band = dataset.GetRasterBand(band_idx)
            array = band.ReadAsArray().astype(np.float32)
            nodata = band.GetNoDataValue()
            invalid = ~np.isfinite(array)
            if nodata is not None:
                invalid |= array == nodata
        finally:
            band, dataset = None, None
        array[invalid] = np.nan
        if is_db:
            with np.errstate(over="ignore", invalid="ignore"):
                array = np.power(10.0, array / 10.0)
        invalid |= ~np.isfinite(array) | (array <= 0)
        sar = np.where(invalid, 0.0, array)[None].astype(np.float32, copy=False)
        invalid = invalid[None]
        if self.augment:
            turns = np.random.randint(4)
            arrays = [np.rot90(value, turns, axes=(-2, -1))
                      for value in (sar, invalid)]
            if np.random.rand() < 0.5:
                arrays = [np.flip(value, axis=-1) for value in arrays]
            if np.random.rand() < 0.5:
                arrays = [np.flip(value, axis=-2) for value in arrays]
            sar, invalid = [np.ascontiguousarray(value) for value in arrays]
        return sar, invalid, file_path, channel_idx


def make_loader(dataset, batch_size, shuffle=False, sampler=None, num_workers=0,
                generator=None, device=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      sampler=sampler, num_workers=num_workers,
                      persistent_workers=False, drop_last=False,
                      pin_memory=device is not None and torch.device(device).type == "cuda",
                      worker_init_fn=seed_worker, generator=generator)
