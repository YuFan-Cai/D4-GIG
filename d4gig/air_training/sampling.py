"""AIR single-look intensity and reproducible all-scene training views."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
import random

import os
import tempfile

import numpy as np
from rasterio.windows import Window
from torch.utils.data import Dataset

from .data import CHANNELS, UNIT, VERSION, _open_radar, make_manifest


SCOPES = ('train', 'validation')
NATIVE_UNIT = 'GF-3 L1A intensity I^2+Q^2'
APPLY_ADAPTATION = 'air-all-scenes-pooled-1500-v1'
ADAPTATION_SCENES = ['Beijing', 'Guangzhou', 'Shanghai']
SOURCE_GROUPS = dict(train=['Beijing'], validation=['Guangzhou'], test=['Shanghai'])
SOURCE_COUNTS = dict(train=750, validation=378, test=414)
POOL_TILES = sum(SOURCE_COUNTS.values())
TRAIN_REGIONS = 1500
MONITOR_REGIONS = 500
MONITOR_SEED = 42
NATIVE_TILE_SIZE = 256
RADAR_KEYS = tuple(channel.lower() for channel in CHANNELS)
ROW_KEYS = ('id', 'tile', 'row', 'col', 'size', *RADAR_KEYS)


def _validate_header(manifest):
    if (manifest.get('version') != VERSION or manifest.get('unit') != UNIT
            or manifest.get('looks') != 1 or manifest.get('channels') != list(CHANNELS)):
        raise ValueError('Expected a native single-look four-polarization AIR split')


def _check_calibration(multiplier, views):
    if (type(multiplier) not in (int, float) or not np.isfinite(multiplier) or multiplier <= 0
            or type(views) is not int or views <= 0):
        raise ValueError('Expected a positive finite AIR intensity calibration')


def _monitor_ids(rows):
    return [row['id'] for row in random.Random(MONITOR_SEED).sample(rows, MONITOR_REGIONS)]


def fixed_monitor_views(rows):
    """Attach one reproducibly selected polarization to each ordered monitor window."""
    channel_rng = random.Random(MONITOR_SEED + 4000)
    return [(row, channel_rng.randrange(len(CHANNELS))) for row in rows]


def build_adaptation_manifest(source_bytes, intensity_multiplier, calibration_views):
    """Reuse frozen native window locations, with no semantic labels in the adaptation manifest."""
    source = json.loads(source_bytes)
    _validate_header(source)
    _check_calibration(intensity_multiplier, calibration_views)
    if (source.get('groups') != SOURCE_GROUPS or source.get('patch_size') != NATIVE_TILE_SIZE
            or len(source['rows']) != POOL_TILES
            or any(sum(row['split'] == role and row['tile'] == SOURCE_GROUPS[role][0]
                       for row in source['rows']) != count for role, count in SOURCE_COUNTS.items())):
        raise ValueError('The source must be the frozen AIR split with 750/378/414 native windows')
    rows = [dict({key: row[key] for key in ROW_KEYS}, split='train') for row in source['rows']]
    manifest = dict(version=VERSION, unit=UNIT, looks=1, channels=list(CHANNELS), consensus=None,
                    patch_size=NATIVE_TILE_SIZE, stride=NATIVE_TILE_SIZE, rows=rows,
                    groups=dict(train=list(ADAPTATION_SCENES), validation=list(ADAPTATION_SCENES), test=[]),
                    d4gig_adaptation=dict(protocol=APPLY_ADAPTATION,
                                          source_split_sha256=hashlib.sha256(source_bytes).hexdigest(),
                                          intensity_multiplier=intensity_multiplier,
                                          calibration_views=calibration_views,
                                          pool_tiles=POOL_TILES, train_regions_per_epoch=TRAIN_REGIONS,
                                          monitor_tiles=MONITOR_REGIONS, monitor_seed=MONITOR_SEED,
                                          monitor_ids=_monitor_ids(rows)))
    adaptation_rows(manifest)
    return manifest


def adaptation_rows(manifest):
    """Return the shared training pool and the fixed within-pool monitor windows."""
    if 'd4gig_adaptation' not in manifest:
        return None
    _validate_header(manifest)
    metadata = manifest['d4gig_adaptation']
    if (not isinstance(metadata, dict) or metadata.get('protocol') != APPLY_ADAPTATION
            or metadata.get('pool_tiles') != POOL_TILES
            or metadata.get('train_regions_per_epoch') != TRAIN_REGIONS
            or metadata.get('monitor_tiles') != MONITOR_REGIONS or metadata.get('monitor_seed') != MONITOR_SEED):
        raise ValueError('Unrecognized AIR all-scene adaptation protocol or counts')
    source_hash = metadata.get('source_split_sha256')
    if not isinstance(source_hash, str) or len(source_hash) != 64 or any(c not in '0123456789abcdef' for c in source_hash):
        raise ValueError('The adaptation manifest must reference a frozen AIR source split SHA-256')
    _check_calibration(metadata.get('intensity_multiplier'), metadata.get('calibration_views'))
    rows = manifest['rows']
    scenes = ADAPTATION_SCENES
    if (len(rows) != POOL_TILES or manifest.get('patch_size') != NATIVE_TILE_SIZE
            or manifest.get('stride') != NATIVE_TILE_SIZE
            or manifest.get('groups') != dict(train=scenes, validation=scenes, test=[])):
        raise ValueError('Expected an AIR adaptation pool from all three scenes and no test split')
    by_id = {}
    radar_paths = {}
    scene_counts = dict.fromkeys(scenes, 0)
    for row in rows:
        if set(row) != {*ROW_KEYS, 'split'} or row['split'] != 'train':
            raise ValueError('AIR adaptation rows must contain only radar paths and window geometry')
        scene, y, x, size = (row[key] for key in ('tile', 'row', 'col', 'size'))
        if (scene not in scene_counts or size != NATIVE_TILE_SIZE
                or any(type(value) is not int or value < 0 or value % size for value in (y, x))
                or row['id'] != f'{scene}_{y}_{x}_{size}' or row['id'] in by_id):
            raise ValueError(f'Invalid or duplicate AIR adaptation window: {row["id"]}')
        paths = tuple(row[key] for key in RADAR_KEYS)
        for value in paths:
            path = PurePosixPath(value)
            if (path.is_absolute() or '..' in path.parts or '\\' in value or ':' in value
                    or path.suffix.lower() not in ('.tif', '.tiff')):
                raise ValueError(f'Invalid relative AIR radar path: {value}')
        if radar_paths.setdefault(scene, paths) != paths:
            raise ValueError(f'Inconsistent radar paths for AIR scene {scene}')
        by_id[row['id']] = row
        scene_counts[scene] += 1
    if (scene_counts != {SOURCE_GROUPS[role][0]: count for role, count in SOURCE_COUNTS.items()}
            or len({path for paths in radar_paths.values() for path in paths}) != len(scenes) * len(RADAR_KEYS)):
        raise ValueError('Expected the source number of native windows and distinct radar files per AIR scene')
    monitor_ids = _monitor_ids(rows)
    if metadata.get('monitor_ids') != monitor_ids:
        raise ValueError('AIR monitor selection does not match the fixed pooled draw')
    return rows, [by_id[row_id] for row_id in monitor_ids]


def read_channel(root, row, channel):
    window = Window(row['col'], row['row'], row['size'], row['size'])
    path = root / row[CHANNELS[channel].lower()]
    with ExitStack() as stack:
        return _open_radar(stack, path).read(window)


class AIRChannelDataset(Dataset):
    def __init__(self, root, rows, multiplier, augment, fixed_channels=None):
        self.root = root
        self.rows = rows
        self.multiplier = np.float32(multiplier)
        self.augment = augment
        self.fixed_channels = fixed_channels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        channel = (int(np.random.randint(len(CHANNELS))) if self.fixed_channels is None
                   else self.fixed_channels[index])
        power, valid = read_channel(self.root, row, channel)
        power = (power * self.multiplier)[None]
        invalid = (~valid)[None]
        if self.augment:
            turns = int(np.random.randint(4))
            views = [np.rot90(value, turns, axes=(-2, -1)) for value in (power, invalid)]
            if np.random.rand() < 0.5:
                views = [np.flip(value, axis=-1) for value in views]
            if np.random.rand() < 0.5:
                views = [np.flip(value, axis=-2) for value in views]
            power, invalid = map(np.ascontiguousarray, views)
        return power, invalid, row['id'], channel


class AIRTrainingData:
    def __init__(self, root, manifest_path):
        self.root = Path(root).resolve(strict=True)
        raw = manifest_path if isinstance(manifest_path, bytes) else Path(manifest_path).read_bytes()
        self.split_sha256 = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        _validate_header(manifest)
        adaptation = adaptation_rows(manifest)
        if adaptation is None:
            raise ValueError('Expected an all-scene AIR adaptation manifest')
        self.rows = dict(zip(SCOPES, adaptation))
        self.groups = manifest['groups']
        self.adaptation = manifest['d4gig_adaptation']
        self.intensity_multiplier = self.adaptation['intensity_multiplier']
        self.calibration_views = self.adaptation['calibration_views']

    def datasets(self, args):
        train = self.rows['train']
        validation = self.rows['validation']
        if args.train_regions_per_epoch != TRAIN_REGIONS or args.valid_regions != MONITOR_REGIONS:
            raise ValueError(f'AIR adaptation uses {TRAIN_REGIONS} training and {MONITOR_REGIONS} monitor views')
        channels = [channel for _, channel in fixed_monitor_views(validation)]
        selection = json.dumps([(row['id'], channel) for row, channel in zip(validation, channels)])
        plan = dict(mode='one-fixed', metric_version='air-d4gig-l1-pooled-one-fixed-v1',
                    selection_sha256=hashlib.sha256(selection.encode()).hexdigest(),
                    channel_counts=[channels.count(channel) for channel in range(len(CHANNELS))],
                    views=len(validation))
        quality = dict(policy='frozen native window locations and per-channel SAR masks',
                       train_tiles=len(train), validation_tiles=len(validation), groups=self.groups,
                       train_regions_per_epoch=TRAIN_REGIONS, monitor_within_training_pool=True,
                       source_split_sha256=self.adaptation['source_split_sha256'])
        training_data = AIRChannelDataset(self.root, train, self.intensity_multiplier,
                                          augment=not args.no_augment)
        validation_data = AIRChannelDataset(self.root, validation, self.intensity_multiplier,
                                            augment=False, fixed_channels=channels)
        return training_data, validation_data, quality, plan

    def configure(self, config):
        config.update(dataset='AIR-PolSAR-Seg-2.0',
                      air_split_sha256=self.split_sha256, air_input_unit=NATIVE_UNIT,
                      air_intensity_multiplier=self.intensity_multiplier,
                      air_intensity_multiplier_views=self.calibration_views,
                      air_groups=self.groups, air_adaptation_protocol=APPLY_ADAPTATION,
                      air_adaptation_source_split_sha256=self.adaptation['source_split_sha256'])


def resolve_split(data_root, output, split=None, scene_config=None, *, read_only=False):
    """Use a supplied manifest or derive the native windows using the published selection."""
    if split is not None:
        return Path(split).resolve(strict=True)
    path = output / 'air_split.json'
    if path.is_file():
        return path
    source = make_manifest(data_root, config=scene_config)
    rows = [row for row in source['rows'] if row['tile'] == 'Beijing']
    views = sorted(rows, key=lambda row: hashlib.sha256(row['id'].encode()).digest())[:64]
    means = []
    for row in views:
        for channel in range(len(CHANNELS)):
            power, valid = read_channel(Path(data_root), row, channel)
            means.append(float(power[valid].mean(dtype=np.float64)))
    center = np.median(means)
    if not np.isfinite(center) or center <= 0:
        raise ValueError('No positive shared calibration in the native Beijing views')
    # File times depend on extraction and are not part of the selected windows.
    source.pop('source_files', None)
    source_bytes = json.dumps(source, sort_keys=True).encode('utf-8')
    manifest = build_adaptation_manifest(source_bytes, 1. / float(center), len(means))
    if read_only:
        return json.dumps(manifest, indent=2).replace('\n', os.linesep).encode('utf-8')
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output, delete=False) as stream:
        json.dump(manifest, stream, indent=2)
    os.replace(stream.name, path)
    return path
