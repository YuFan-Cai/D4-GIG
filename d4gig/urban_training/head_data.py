"""Load deterministic genuine SAR patches from disjoint UrbanSARFloods events."""

from collections import deque
from hashlib import sha256
from pathlib import Path, PurePosixPath

import numpy as np
from .gdal_compat import gdal


VALIDATION_EVENTS = ("20231114_Beledweyne", "20210324_Sydney")
BAND_NAMES = {7: "post_vh", 8: "post_vv"}
WINDOW_TRIES = 8


def _list_root(data_root):
    root = Path(data_root).expanduser().resolve()
    for listed in (root / "urban_sar_floods", root / "Raw" / "urban_sar_floods", root):
        if all((listed / name).is_file() for name in ("Train_dataset.txt", "Valid_dataset.txt")):
            return listed
    raise FileNotFoundError(f"Expected UrbanSARFloods Train_dataset.txt and Valid_dataset.txt under {root}.")


def _read_list(root, name):
    paths = set()
    for line in (root / name).read_text(encoding="utf-8-sig").splitlines():
        path = line.strip().replace("\\", "/")
        if not path:
            continue
        # The official lists prefix their dataset-relative names with "../".
        while path.startswith("../"):
            path = path[3:]
        entry = PurePosixPath(path)
        if (entry.is_absolute() or ".." in entry.parts or ":" in path or
                entry.suffix.lower() not in (".tif", ".tiff") or "_ID_" not in entry.stem):
            raise ValueError(f"Unexpected UrbanSARFloods tile in {name}: {line}")
        paths.add(entry)
    return sorted(paths)


def _event(path):
    return path.stem.split("_ID_", 1)[0]


def _shuffled(paths, rng):
    return [paths[index] for index in rng.permutation(len(paths))]


def _validation_paths(paths, rng):
    groups = [deque(_shuffled([path for path in paths if _event(path) == event], rng))
              for event in VALIDATION_EVENTS]
    for event, group in zip(VALIDATION_EVENTS, groups):
        if not group:
            raise ValueError(f"The official validation list is missing the reserved event {event}.")
    pair_index = 0
    while any(groups):
        # Reverse the event order every second pair so neither event is tied to one polarization.
        for group in (groups if pair_index % 2 == 0 else reversed(groups)):
            if group:
                yield group.popleft()
        pair_index += 1


def _read_patch(path, band_number, size, rng):
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None or dataset.RasterCount < band_number:
        raise ValueError(f"Missing UrbanSARFloods band {band_number}: {path}")
    nx, ny = dataset.RasterXSize - size + 1, dataset.RasterYSize - size + 1
    if nx <= 0 or ny <= 0:
        return None
    band = dataset.GetRasterBand(band_number)
    nodata = band.GetNoDataValue()
    mask_band = None if band.GetMaskFlags() & gdal.GMF_ALL_VALID else band.GetMaskBand()
    choices = rng.choice(nx * ny, size=min(nx * ny, WINDOW_TRIES), replace=False)
    for index in choices:
        y, x = divmod(int(index), nx)
        db = band.ReadAsArray(x, y, size, size).astype(np.float32, copy=False)
        if not np.isfinite(db).all() or (nodata is not None and np.any(db == nodata)):
            continue
        if mask_band is not None and not mask_band.ReadAsArray(x, y, size, size).all():
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            intensity = np.power(10.0, db / 10.0)
        if np.all(np.isfinite(intensity) & (intensity > 0.)):
            return intensity, x, y
    return None


def _sample(root, candidates, count, size, rng, split, *, repeat=False):
    patches = np.empty((count, 1, size, size), dtype=np.float32)
    records = []
    skipped = {"missing_tiles": 0, "no_valid_window": 0}
    sweep = 0
    while True:
        accepted_before = len(records)
        for relative in candidates:
            path = root.joinpath(*relative.parts)
            if not path.is_file():
                skipped["missing_tiles"] += 1
                continue
            band = 7 + len(records) % 2
            chosen = _read_patch(path, band, size, rng)
            if chosen is None:
                skipped["no_valid_window"] += 1
                continue
            image, x, y = chosen
            patches[len(records), 0] = image
            record = dict(tile=relative.as_posix(), event=_event(relative), band=band,
                          polarization=BAND_NAMES[band], x=x, y=y, width=size, height=size,
                          patch_sha256=sha256(image.tobytes()).hexdigest())
            if repeat:
                record['training_sweep'] = sweep
            records.append(record)
            if len(records) == count:
                return patches, records, skipped
        if not repeat or len(records) == accepted_before:
            break
        candidates = _shuffled(candidates, rng)
        sweep += 1
    raise ValueError(f"Found only {len(records)} fully valid {split} patches of {count} requested. {skipped}")


def make_batches(data_root, steps, batch_size, validation_tiles, seed, patch_size=128, *, training_count=None):
    """Return training patches, validation patches and a JSON-serializable receipt.

    Arrays are float32 N1HW physical intensity with every pixel valid. Each
    sample comes from a different TIFF within each sweep. A custom training
    count allows new windows from the same training TIFFs in later sweeps.
    Validation uses two fixed events and its own sampling stream.
    """
    if min(steps, batch_size, validation_tiles, patch_size) < 1:
        raise ValueError("Steps, batch size, validation tiles and patch size must be positive.")
    root = _list_root(data_root)
    train = [path for path in _read_list(root, "Train_dataset.txt") if _event(path) not in VALIDATION_EVENTS]
    validation = _read_list(root, "Valid_dataset.txt")
    if set(train) & set(validation):
        raise ValueError("The selected official training and validation TIFF lists overlap.")
    train_seed, valid_seed = np.random.SeedSequence(seed).spawn(2)
    train_rng, valid_rng = np.random.default_rng(train_seed), np.random.default_rng(valid_seed)
    gdal.UseExceptions()
    train_patches, train_records, train_skips = _sample(
        root, _shuffled(train, train_rng), steps * batch_size if training_count is None else training_count,
        patch_size, train_rng, "training", repeat=training_count is not None)
    valid_patches, valid_records, valid_skips = _sample(
        root, _validation_paths(validation, valid_rng), validation_tiles, patch_size, valid_rng, "validation")
    if validation_tiles >= len(VALIDATION_EVENTS) and {row["event"] for row in valid_records} != set(VALIDATION_EVENTS):
        raise ValueError("Could not read fully valid patches from both reserved validation events.")
    receipt = dict(dataset=str(root), seed=int(seed), patch_size=int(patch_size), input_looks=4,
                   train_list="Train_dataset.txt", validation_list="Valid_dataset.txt",
                   validation_events=list(VALIDATION_EVENTS), train=train_records, validation=valid_records,
                   train_skips=train_skips, validation_skips=valid_skips)
    return train_patches, valid_patches, receipt
