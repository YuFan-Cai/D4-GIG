"""Read AIR-PolSAR-Seg-2.0 native L1A scenes and select disjoint tiles."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import warnings

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window
from tqdm import tqdm



CLASSES = ("water", "vegetation", "bare land", "road", "building", "mountain")
CHANNELS = ("HH", "HV", "VH", "VV")
IGNORE = 255
VERSION = "air-polsar-seg-2.0-native-sl-iq-v1"
UNIT = "single-look-iq"
PALETTE = ((0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
           (255, 255, 0), (255, 0, 255))
SCENES = {
    "Beijing": ("2", ("bj", "beijing", "北京")),
    "Guangzhou": ("1", ("gz", "guangzhou", "广州")),
    "Shanghai": ("3", ("sh", "shanghai", "上海")),
}
DEFAULT_ROLES = {"Beijing": "train", "Guangzhou": "validation", "Shanghai": "test"}
DEFAULT_COUNTS = dict(train=750, validation=378, test=414)
DEFAULT_MIN_VALID_FRACTION = .98
RADAR_NAME = re.compile(r"(.+)_(hh|hv|vh|vv)$", re.I)
LABEL_ENCODINGS = ("rgb", "index-0", "index-1")


def _relative_file(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError(f"Expected an extracted TIFF under {root}: {name}")
    return path.relative_to(root).as_posix()


def _one(matches, description):
    if len(matches) != 1:
        raise ValueError(f"Expected one {description}, found {len(matches)}. "
                         "Provide --scene-config for explicit paths.")
    return matches[0]


def _discover(root):
    paths = sorted(p for p in root.rglob("*") if p.is_file() and
                   p.suffix.lower() in (".tif", ".tiff"))
    if not paths:
        raise FileNotFoundError(f"No TIFFs in {root}. Extract the three original scene archives first.")
    scenes = {}
    for scene, (index, aliases) in SCENES.items():
        label = _one([p for p in paths if p.stem.casefold() == f"{index}_gt_modify"],
                     f"refined {scene} truth raster ({index}_gt_modify.tiff)")
        data = {}
        for channel in CHANNELS:
            named, nearby = [], []
            for path in paths:
                match = RADAR_NAME.fullmatch(path.stem)
                if match is None or match.group(2).upper() != channel or "patch" in path.stem.casefold():
                    continue
                prefix = match.group(1).casefold()
                local_folder = path.parent == label.parent or path.parent == label.parent.parent
                if prefix in aliases:
                    named.append(path)
                elif local_folder:
                    nearby.append(path)
            data[channel.lower()] = _one(named or nearby, f"raw {scene} {channel} raster").relative_to(root).as_posix()
        scenes[scene] = dict(data, label=label.relative_to(root).as_posix(),
                             split=DEFAULT_ROLES[scene], label_encoding="rgb")
    return scenes


def _load_scenes(root, config):
    if config is None:
        return _discover(root)
    raw = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    sources = raw.get("scenes", raw)
    if not isinstance(sources, dict) or len(sources) != 3:
        raise ValueError("Provide exactly three distinct scenes with train, validation and test roles.")
    scenes = {}
    for name, item in sources.items():
        if not isinstance(item, dict) or not re.fullmatch(r"[\w-]+", name):
            raise ValueError(f"Invalid scene entry: {name!r}")
        keys = {str(key).lower(): value for key, value in item.items()}
        encoding = keys.get("label_encoding", "rgb")
        if encoding not in LABEL_ENCODINGS:
            raise ValueError(f"Choose a label encoding from {LABEL_ENCODINGS}")
        required = ("label", *[channel.lower() for channel in CHANNELS])
        missing = set(required).difference(keys)
        if missing:
            raise ValueError(f"{name} missing paths for {sorted(missing)}")
        scenes[name] = dict({key: _relative_file(root, keys[key]) for key in required},
                            split=keys.get("split"), label_encoding=encoding)
    if {row["split"] for row in scenes.values()} != set(DEFAULT_ROLES.values()):
        raise ValueError("Use one complete parent scene for each of train, validation and test.")
    all_files = [row[key] for row in scenes.values() for key in ("label", "hh", "hv", "vh", "vv")]
    if len(all_files) != len(set(all_files)):
        raise ValueError("Each scene and polarization must refer to its own raster.")
    return scenes


def _check_grid(source, label, description):
    if (source.width, source.height) != (label.width, label.height):
        raise ValueError(f"Radar and truth shapes differ for {description}: "
                         f"{(source.height, source.width)} vs {(label.height, label.width)}")
    if source.crs is not None and label.crs is not None:
        if source.crs != label.crs or not source.transform.almost_equals(label.transform):
            raise ValueError(f"Radar and truth use different grids for {description}")


def _component_valid(source, index, window, values):
    valid = source.read_masks(index, window=window) != 0
    if source.nodatavals[index - 1] == 0 and any(
            flag.name == "nodata" for flag in source.mask_flag_enums[index - 1]):
        # A single zero quadrature component is a legitimate sample. The
        # final positive-intensity check discards an all-zero I/Q pair.
        valid |= values == 0
    return valid


@dataclass
class IQRaster:
    primary: object
    secondary: object = None

    @property
    def layout(self):
        if self.secondary is not None:
            return "two I/Q TIFF pages"
        if self.primary.count == 2:
            return "two I/Q TIFF bands"
        return "complex TIFF band"

    def read(self, window):
        source = self.primary
        if self.secondary is not None:
            real = source.read(1, window=window, out_dtype="float32")
            imag = self.secondary.read(1, window=window, out_dtype="float32")
            valid = (_component_valid(source, 1, window, real) &
                     _component_valid(self.secondary, 1, window, imag))
        elif source.count == 2:
            real, imag = source.read((1, 2), window=window, out_dtype="float32")
            valid = (_component_valid(source, 1, window, real) &
                     _component_valid(source, 2, window, imag))
        else:
            values = source.read(1, window=window, out_dtype="complex64")
            real, imag = values.real, values.imag
            valid = source.read_masks(1, window=window) != 0
        power = real * real + imag * imag
        valid &= np.isfinite(power) & (power > 0)
        return np.where(valid, power, 0.).astype(np.float32, copy=False), valid


def _open_tiff(stack, path):
    # AIR L1A imagery and labels are paired on the native pixel grid.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Dataset has no geotransform",
                                category=NotGeoreferencedWarning)
        return stack.enter_context(rasterio.open(path))


def _open_radar(stack, path):
    source = _open_tiff(stack, path)
    if source.count == 2 and all(dtype in ("int16", "float32", "float64") for dtype in source.dtypes):
        return IQRaster(source)
    if source.count == 1 and source.dtypes[0].startswith("complex"):
        return IQRaster(source)
    if len(source.subdatasets) == 2:
        pages = [_open_tiff(stack, name) for name in source.subdatasets]
        if all(page.count == 1 and page.dtypes[0] == "int16" for page in pages):
            _check_grid(pages[0], pages[1], str(path))
            return IQRaster(*pages)
    raise ValueError(f"Expected native L1A I/Q pairs, not a detected amplitude raster: {path}")


def _open_scene(stack, root, row):
    label = _open_tiff(stack, root / row["label"])
    radar = [_open_radar(stack, root / row[pol.lower()]) for pol in CHANNELS]
    for pol, image in zip(CHANNELS, radar):
        _check_grid(image.primary, label, f"{row['id']} {pol}")
        _check_grid(image.primary, radar[0].primary, f"{row['id']} {pol} to {CHANNELS[0]}")
    return label, radar


def _read_labels(source, window, encoding):
    if encoding in ("index-0", "index-1"):
        if source.count != 1:
            raise ValueError("Indexed labels require a one-band TIFF.")
        values = source.read(1, window=window)
        start = 0 if encoding == "index-0" else 1
        valid = ((source.read_masks(1, window=window) != 0) &
                 np.isin(values, np.arange(start, start + len(CLASSES))))
        return np.where(valid, values.astype(np.int64) - start, IGNORE)

    if source.count >= 3:
        rgb = source.read((1, 2, 3), window=window)
        valid = source.dataset_mask(window=window) != 0
    elif source.count == 1:
        try:
            color_map = source.colormap(1)
        except ValueError as error:
            raise ValueError("Expected an RGB/palette truth raster. Set label_encoding explicitly "
                             "for integer class labels.") from error
        index = source.read(1, window=window)
        lookup = np.zeros((max(color_map) + 1, 3), dtype=np.uint8)
        for code, color in color_map.items():
            lookup[code] = color[:3]
        in_range = (index >= 0) & (index < len(lookup))
        rgb = np.moveaxis(lookup[np.where(in_range, index, 0)], -1, 0)
        valid = in_range & (source.read_masks(1, window=window) != 0)
    else:
        raise ValueError("Expected an RGB/palette truth raster.")
    target = np.full(rgb.shape[1:], IGNORE, dtype=np.int64)
    for index, color in enumerate(PALETTE):
        target[valid & (rgb == np.asarray(color)[:, None, None]).all(axis=0)] = index
    return target


def _read_window(label, radar, window, encoding):
    powers, masks = zip(*(image.read(window) for image in radar))
    target = _read_labels(label, window, encoding)
    valid = np.stack(masks)
    target[~valid.all(axis=0)] = IGNORE
    return np.stack(powers), valid, target


def _sample_order(row, seed):
    return hashlib.sha256(f"{seed}/{row['id']}".encode()).digest()


def make_manifest(root, config=None, min_valid_fraction=DEFAULT_MIN_VALID_FRACTION,
                  seed=42, patch_size=256, train_count=DEFAULT_COUNTS["train"],
                  validation_count=DEFAULT_COUNTS["validation"], test_count=DEFAULT_COUNTS["test"]):
    root = Path(root).resolve(strict=True)
    if patch_size < 32 or patch_size % 32:
        raise ValueError("Patch size must be a multiple of 32 for the model backbones.")
    if not 0 < min_valid_fraction <= 1:
        raise ValueError("Minimum valid fraction must be in (0, 1].")
    caps = dict(train=train_count, validation=validation_count, test=test_count)
    if min(caps.values()) < 1:
        raise ValueError("Patch count caps must be positive.")
    scenes = _load_scenes(root, config)
    rows, totals, reports, excluded = [], {}, {}, []
    groups = {split: [] for split in caps}
    identities = {}
    for name, scene in sorted(scenes.items()):
        split = scene["split"]
        groups[split].append(name)
        candidates = []
        with ExitStack() as stack:
            label, radar = _open_scene(stack, root, dict(scene, id=name))
            grid = [(row, col) for row in range(0, label.height - patch_size + 1, patch_size)
                    for col in range(0, label.width - patch_size + 1, patch_size)]
            for row, col in tqdm(grid, desc=f"{name} valid SAR + label", mininterval=5):
                tile = dict(scene, id=f"{name}_{row}_{col}_{patch_size}", tile=name, date="slc",
                            row=row, col=col, size=patch_size)
                _, _, target = _read_window(label, radar, Window(col, row, patch_size, patch_size),
                                            scene["label_encoding"])
                valid = target != IGNORE
                fraction = float(valid.mean())
                if fraction < min_valid_fraction:
                    excluded.append(tile["id"])
                    continue
                tile["valid_fraction"] = fraction
                tile["class_counts"] = np.bincount(target[valid], minlength=len(CLASSES)).tolist()
                candidates.append(tile)
            scene_shape = [label.height, label.width]
        if not candidates:
            raise ValueError(f"No {name} patches pass the common valid fraction {min_valid_fraction}.")
        selected = sorted(candidates, key=lambda row: _sample_order(row, seed))[:caps[split]]
        totals[split] = np.sum([row["class_counts"] for row in selected], axis=0).tolist()
        reports[split] = dict(scene=name, shape=scene_shape, grid_patches=len(grid),
                              eligible=len(candidates), selected=len(selected), cap=caps[split],
                              min_selected_valid_fraction=min(row["valid_fraction"] for row in selected),
                              classes_present=[label for label, count in zip(CLASSES, totals[split]) if count])
        rows.extend(selected)
        for key in ("hh", "hv", "vh", "vv", "label"):
            relative = scene[key]
            stat = (root / relative).stat()
            identities[relative] = dict(bytes=stat.st_size, modified_ns=stat.st_mtime_ns)
    return dict(version=VERSION, unit=UNIT, looks=1, consensus=None, seed=seed,
                min_valid_fraction=min_valid_fraction, patch_size=patch_size, stride=patch_size,
                channels=list(CHANNELS), classes=list(CLASSES), groups=groups,
                class_pixel_totals=totals, report=reports, excluded=excluded,
                source_files=identities, rows=rows)
