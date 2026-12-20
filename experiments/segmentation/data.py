"""Read fixed windows and construct unstandardized downstream inputs."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window
import torch

from d4gig.aggregation.model import scale_gig
from d4gig.aggregation.runtime import add_look, build_inputs, correct_gig
from d4gig.air_inference import air_tile_seed
from d4gig.air_training.data import _open_scene, _read_window, make_manifest
from d4gig.predictive_kl import predictive_kl


def urban_split():
    plan = json.loads(Path(__file__).with_name("urban_windows.json").read_bytes())
    if sha256(json.dumps(plan).encode()).hexdigest() != (
            "85113f355242bf2f397a31151b501537af8e0d97dafaff3402b8c710a933bda8"):
        raise ValueError("UrbanSAR window plan changed.")
    return plan


def urban_key(path, x, y):
    return sha256(f"{path}:{x},{y},128,128".encode()).hexdigest()[:24]


@torch.no_grad()
def urban_kl(engine, db, key):
    """Use one four-image draw batch, as in the flood experiment."""
    seed = sha256(f"Urban32:D4-GIG:16042:{key}".encode("ascii")).digest()
    seed = int.from_bytes(seed[:8], "little") % 2**63
    z = torch.as_tensor(np.power(np.float32(10), db / np.float32(10)), device=engine.device)[:, None]
    valid = torch.ones_like(z, dtype=torch.bool)
    groups, held = build_inputs(engine.backbone, z, valid, seed, (10,))
    item = groups[10]
    post = correct_gig(add_look(scale_gig(item.baseline, engine.head(item.features)), held, 1.), z, valid)
    maps = [predictive_kl(post[i + 2].flatten(1), post[i].flatten(1)) for i in (1, 0)]
    return np.log1p(torch.stack(maps).reshape(2, *db.shape[1:]).cpu().numpy())


def urban_truth(band, labels, key):
    """Use the three-class band directly, or validate an aligned subclass mask."""
    if labels is None:
        if not np.isin(band, (0, 1, 2)).all():
            raise ValueError("Expected original classes 0, 1, 2 in band 9. Supply --labels for binary tiles.")
        return band.astype(np.uint8)
    with Image.open(labels / f"{key}.png") as image:
        truth = np.asarray(image)
    if (truth.shape != band.shape or not np.isin(truth, [0, 1, 2]).all()
            or not np.array_equal(truth > 0, band > 0)):
        raise ValueError(f"Wrong aligned label at {key}.")
    return truth


def urban_samples(raw, labels, engine, limit):
    plan = urban_split()
    for role, rows in plan.items():
        total = np.zeros(3, dtype=np.int64)
        for path, x, y in rows[:limit]:
            key = urban_key(path, x, y)
            with rasterio.open(raw / path) as src:
                data = src.read([5, 6, 7, 8, 9], window=Window(x, y, 128, 128),
                                masked=True, out_dtype="float32")
            if data.shape != (5, 128, 128) or data.mask.any() or not np.isfinite(data.data).all():
                raise ValueError(f"Invalid source grid or mask at {key}.")
            db = data.data[:4]
            if not np.any(db, axis=0).all() or not np.isin(data.data[4], [0, 1, 2, 255]).all():
                raise ValueError(f"Invalid SAR or label value at {key}.")
            truth = urban_truth(data.data[4], labels, key)
            total += np.bincount(truth.ravel(), minlength=3)
            # Both dates are retained to fit the same per-polarization normalization.
            feat = [db[[1, 0]], db[[3, 2]], (db[2:] - db[:2])[[1, 0]]]
            if engine:
                feat.append(urban_kl(engine, db, key))
            values = np.concatenate(feat)
            yield role, values, truth, None
        expected = [1915703, 285523] if role == "train" else [1914417, 199758]
        if limit is None and total[1:].tolist() != expected:
            raise ValueError(f"Unexpected {role} subclass counts. Check the tile version or supply --labels.")


def air_features(engine, row_id, power, valid):
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(valid, np.log(power), 0.)
    if not engine:
        return raw, valid
    means, shapes = [], []
    for i in range(4):
        result = engine.predict(power[i], valid[i], seed=air_tile_seed(row_id, i))
        if not np.array_equal(valid[i], result["valid"]):
            raise ValueError(f"AIR mask mismatch at {row_id}.")
        alpha, gamma, lam = result["post"]
        means.append(np.log(result["mmse"]))
        shapes.extend((alpha, 0.5 * (np.log(gamma) + np.log(lam))))
    masks = np.concatenate([valid, valid, valid.repeat(2, axis=0)])
    return np.where(masks, np.concatenate([raw, means, shapes]), 0.), masks


def air_samples(raw, engine, limit):
    plan = make_manifest(raw)
    ids = "\n".join(r["id"] for r in plan["rows"])
    if sha256(ids.encode()).hexdigest() != "ca8e46b5383afb62fdea21720bcb5b8ae7733562ad1b66d2d9f2fbe896181bd2":
        raise ValueError("AIR window IDs do not match the published partition.")
    totals = plan["class_pixel_totals"]
    if sum(totals["validation"]) != 24751930 or sum(totals["test"]) != 27046110:
        raise ValueError("AIR evaluation mask differs from the two-city protocol.")
    for role in ("train", "validation", "test"):
        rows = [r for r in plan["rows"] if r["split"] == role]
        with ExitStack() as files:
            label, radar = _open_scene(files, raw, rows[0])
            for row in rows[:limit]:
                win = Window(row["col"], row["row"], 256, 256)
                power, valid, truth = _read_window(label, radar, win, row["label_encoding"])
                values, mask = air_features(engine, row["id"], power, valid)
                yield role, values, truth, mask
