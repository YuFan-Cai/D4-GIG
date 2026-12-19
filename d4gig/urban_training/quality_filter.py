"""Deterministic region/channel eligibility before sampling or validation.

The validity conversion matches experiment_core.dataReader. A channel needs
enough finite positive observations, and each nonempty target phase needs
at least one valid non-target anchor. Empty target phases are allowed. This is an input-quality policy, not a despeckling
quality metric, and never substitutes a target-containing scale estimate.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np
try:
    from .gdal_compat import gdal
except ImportError:
    from gdal_compat import gdal
from torch.utils.data import Dataset
from tqdm import tqdm

if __package__:
    from . import experiment_core as core
    from d4gig.support16.progress import progress_options
    from .strict_scale import (partition_labels, TRAIN_PARTITION_SEEDS,
                               EVAL_PARTITION_SEEDS, PARTITION_POLICY)
else:
    import experiment_core as core
    from d4gig.support16.progress import progress_options
    from strict_scale import (partition_labels, TRAIN_PARTITION_SEEDS,
                              EVAL_PARTITION_SEEDS, PARTITION_POLICY)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE = SCRIPT_DIR / "Cache" / "quality_index.json"
CACHE_VERSION = "sar-aperiodic-source-anchor-all-seed-channel-index-v1"
PARTITION_SEEDS = tuple(dict.fromkeys(TRAIN_PARTITION_SEEDS + EVAL_PARTITION_SEEDS))


def _options(min_valid_fraction, block_size):
    fraction = float(min_valid_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("min_valid_fraction must be finite and between 0 and 1")
    if isinstance(block_size, bool) or int(block_size) != block_size or block_size != 2:
        raise ValueError("block_size must be 2 for the four-parity tile")
    return fraction, int(block_size)


def _path_record(value):
    path = Path(value).expanduser().resolve()
    stat = path.stat()
    if not path.is_file():
        raise ValueError("Quality index input is not a file: %s" % path)
    return dict(path=str(path), size=int(stat.st_size), mtime_ns=int(stat.st_mtime_ns))


def _input_record(item):
    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError("Paired region input must be (post_path, pre_path)")
        return dict(kind="paired-linear", files=[_path_record(value) for value in item])
    return dict(kind="urban-db", files=[_path_record(item)])


def _read_valid(dataset, band_index, path, is_db):
    if dataset.RasterCount < band_index:
        raise ValueError("Missing band %d: %s" % (band_index, path))
    band = dataset.GetRasterBand(band_index)
    array = band.ReadAsArray()
    if array is None or array.ndim != 2 or not array.size:
        raise ValueError("Cannot read a nonempty 2-D band %d: %s" % (band_index, path))
    array = array.astype(np.float32)
    nodata = band.GetNoDataValue()
    invalid = ~np.isfinite(array)
    if nodata is not None:
        invalid |= array == nodata
    array[invalid] = np.nan
    if is_db:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            array = np.power(10.0, array / 10.0)
    return np.isfinite(array) & (array > 0)


def _scan_region(record, min_valid_fraction, block_size, patterns):
    """Open each source once and read only the bands used by dataReader."""
    opened = []
    try:
        for source in record["files"]:
            dataset = gdal.Open(source["path"], gdal.GA_ReadOnly)
            if dataset is None:
                raise ValueError("Cannot open SAR input: %s" % source["path"])
            opened.append(dataset)
        if record["kind"] == "paired-linear":
            # The base reader orders tuple paths as post, pre.
            selections = ((1, 2, False), (1, 1, False),
                          (0, 2, False), (0, 1, False))
        else:
            selections = tuple((0, 5 + channel, True) for channel in range(4))
        entries = []
        expected_shape = None
        for source_index, band_index, is_db in selections:
            path = record["files"][source_index]["path"]
            valid = _read_valid(opened[source_index], band_index, path, is_db)
            height, width = valid.shape
            if expected_shape is not None and valid.shape != expected_shape:
                raise ValueError("Paired region channels have different shapes: %s" % path)
            expected_shape = valid.shape
            if height % block_size or width % block_size:
                raise ValueError(
                    "Quality-index inputs must satisfy the strict fold size contract: "
                    "%s has %dx%d, block_size=%d" % (path, height, width, block_size))
            shape = (height, width)
            if shape not in patterns:
                patterns[shape] = [partition_labels(height,width,seed=seed).numpy()
                                   for seed in PARTITION_SEEDS]
            partition_counts = [np.bincount(labels[valid],minlength=4).tolist()
                                for labels in patterns[shape]]
            counts = [int(value) for value in partition_counts[0]]
            total = int(np.count_nonzero(valid))
            anchors = [total - count for count in counts]
            fraction = float(total) / float(valid.size)
            # Empty target phases are harmless. Reject only a phase which has
            # observations but cannot be predicted from ANY other phase.
            unsupported_partitions = sum(any(target > 0 and total-target == 0
                                             for target in values)
                                         for values in partition_counts)
            no_anchor = total == 0 or unsupported_partitions > 0
            entries.append(dict(valid_fraction=fraction,
                                fold_valid_counts=counts,
                                fold_anchor_counts=anchors,
                                fold_available=[a > 0 and t > 0
                                                for t, a in zip(counts, anchors)],
                                low_valid=fraction < min_valid_fraction,
                                no_anchor=no_anchor,
                                unsupported_partition_count=int(unsupported_partitions)))
        eligible = [index for index, entry in enumerate(entries)
                    if not entry["low_valid"] and not entry["no_anchor"]]
        return dict(shape=list(expected_shape), channels=entries, eligible_channels=eligible)
    finally:
        # Releasing the list closes the GDAL datasets without retaining handles.
        opened.clear()


def _valid_cache(payload, fingerprint, region_count):
    if (not isinstance(payload, dict) or payload.get("version") != CACHE_VERSION
            or payload.get("filter_sha256") != fingerprint):
        return False
    entries = payload.get("entries")
    if not isinstance(entries, list) or len(entries) != region_count:
        return False
    try:
        for entry in entries:
            channels = entry["channels"]
            if not isinstance(channels, list) or len(channels) != 4:
                return False
            expected = []
            for index, channel in enumerate(channels):
                if (not math.isfinite(channel["valid_fraction"])
                        or not 0 <= channel["valid_fraction"] <= 1
                        or len(channel["fold_valid_counts"]) != 4
                        or any(type(value) is not int or value < 0
                               for value in channel["fold_valid_counts"])
                        or type(channel["low_valid"]) is not bool
                        or type(channel["no_anchor"]) is not bool):
                    return False
                counts = channel["fold_valid_counts"]
                total = sum(counts)
                anchors = [total - count for count in counts]
                available = [a > 0 and t > 0 for t, a in zip(counts, anchors)]
                unsupported = channel.get("unsupported_partition_count")
                if type(unsupported) is not int or not 0 <= unsupported <= len(PARTITION_SEEDS):
                    return False
                no_anchor = total == 0 or unsupported > 0
                if any(t > 0 and a == 0 for t,a in zip(counts,anchors)) and not no_anchor:
                    return False
                if (channel.get("fold_anchor_counts") != anchors
                        or channel.get("fold_available") != available
                        or channel["no_anchor"] != no_anchor):
                    return False
                if not channel["low_valid"] and not channel["no_anchor"]:
                    expected.append(index)
            if entry["eligible_channels"] != expected:
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with open(temporary, "w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.flush()
            os.fsync(output.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


class QualityCachePending(ValueError):
    """Read-only configuration checks need a normal run to build the cache."""


def build_quality_index(paths, min_valid_fraction=0.05, block_size=2,
                        cache_path=None, write_cache=True, allow_scan=True):
    """Return kept paths, their eligible channel IDs, and filter provenance.

    An unchanged path list and source size/mtime signature can share one cache
    across K profiles. write_cache=False may reuse a cache but never creates
    directories or files. allow_scan=False refuses a missing/stale cache
    instead of reading image pixels. Input read errors are raised, never counted as
    quality exclusions. Low-valid and missing-anchor reason counts can overlap.
    """
    fraction, block_size = _options(min_valid_fraction, block_size)
    paths = list(paths)
    records = [_input_record(item) for item in paths]
    signature = dict(version=CACHE_VERSION, min_valid_fraction=fraction,
                     block_size=block_size, fold_policy=PARTITION_POLICY,
                     partition_seeds=list(PARTITION_SEEDS),inputs=records,
                     conversion="dataReader-float32-db-bands5to8-paired-linear-v1")
    encoded = json.dumps(signature, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    fingerprint = hashlib.sha256(encoded).hexdigest()
    cache = Path(cache_path) if cache_path is not None else DEFAULT_CACHE
    payload = None
    if cache.is_file():
        try:
            with open(cache, encoding="utf-8") as source:
                candidate = json.load(source)
            if _valid_cache(candidate, fingerprint, len(paths)):
                payload = candidate
        except (OSError, ValueError, TypeError):
            pass  # A derived cache can be rebuilt; source read errors cannot.
    cache_used = payload is not None
    if payload is None:
        if not allow_scan:
            raise QualityCachePending("Quality cache is missing, stale, or incompatible; image scan deferred")
        patterns = {}
        entries = []
        with tqdm(records, desc="Quality", **progress_options()) as progress:
            for record in progress:
                entries.append(_scan_region(record, fraction, block_size, patterns))
        payload = dict(version=CACHE_VERSION, filter_sha256=fingerprint,
                       signature=signature, entries=entries)
        if write_cache:
            _atomic_json(cache, payload)
    entries = payload["entries"]
    eligible = [entry["eligible_channels"] for entry in entries]
    kept = [index for index, channels in enumerate(eligible) if channels]
    total_views = 4 * len(paths)
    eligible_views = sum(len(channels) for channels in eligible)
    report = dict(
        version=CACHE_VERSION, filter_sha256=fingerprint,
        min_valid_fraction=fraction, block_size=block_size, target_folds=4,
        input_regions=len(paths), eligible_regions=len(kept),
        excluded_regions=len(paths) - len(kept),
        input_views=total_views, eligible_views=eligible_views,
        excluded_views=total_views - eligible_views,
        low_valid_views=sum(int(channel["low_valid"]) for entry in entries
                            for channel in entry["channels"]),
        no_anchor_views=sum(int(channel["no_anchor"]) for entry in entries
                            for channel in entry["channels"]),
        eligible_views_per_channel=[sum(channel in channels for channels in eligible)
                                    for channel in range(4)],
        channel_names=list(core.CHANNEL_NAMES), cache_used=cache_used,
        cache_path=str(cache.resolve()),
        cache_written=bool(write_cache and not cache_used),
        reason_counts_may_overlap=True)
    return [paths[index] for index in kept], [eligible[index] for index in kept], report


class EligibleChannelDataset(Dataset):
    """One uniformly selected eligible channel per region, with base augmentation."""
    def __init__(self, paths, eligible_channels, augment=True):
        self.paths = list(paths)
        values = list(eligible_channels)
        if len(self.paths) != len(values):
            raise ValueError("Each region needs its eligible channel list")
        self.eligible_channels = []
        for channels in values:
            channels = list(channels)
            if (not channels or any(isinstance(value, bool)
                                    or not isinstance(value, (int, np.integer))
                                    or not 0 <= value <= 3 for value in channels)
                    or len(set(channels)) != len(channels)):
                raise ValueError("Eligible channel lists must contain unique IDs in 0..3")
            self.eligible_channels.append(sorted(int(value) for value in channels))
        self.reader = core.dataReader(self.paths, channel_mode="all", augment=augment)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index < 0:
            index += len(self.paths)
        if not 0 <= index < len(self.paths):
            raise IndexError(index)
        channels = self.eligible_channels[index]
        channel = channels[int(np.random.randint(len(channels)))]
        return self.reader[4 * index + channel]
