"""Deterministic validation views, independent of K, epoch and training RNG."""
import hashlib
import json
from pathlib import Path
import random


def _identity(item):
    values = item if isinstance(item, tuple) else (item,)
    return [str(Path(value).expanduser().resolve()) for value in values]


def make_validation_plan(paths, eligible_channels, seed=42, max_regions=1000,
                         channels="one-fixed"):
    """Select regions as before, then one fixed eligible channel or all of them.

    The private channel generator is separate from the region generator and
    all global Python, NumPy and Torch random states. Returned indices address
    experiment_core.dataReader(paths, channel_mode="all").
    """
    paths, eligible_channels = list(paths), list(eligible_channels)
    if channels not in ("one-fixed", "all"):
        raise ValueError("validation channels must be 'one-fixed' or 'all'")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("validation seed must be an integer")
    if isinstance(max_regions, bool) or not isinstance(max_regions, int) or max_regions < 1:
        raise ValueError("max_regions must be a positive integer")
    if len(paths) != len(eligible_channels):
        raise ValueError("Each validation region needs its eligible channel list")
    eligible = []
    for values in eligible_channels:
        values = list(values)
        if (not values or any(isinstance(value, bool) or not isinstance(value, int)
                              or not 0 <= value <= 3 for value in values)
                or len(set(values)) != len(values)):
            raise ValueError("Eligible channels must contain unique integer IDs in 0..3")
        eligible.append(sorted(values))
    regions = random.Random(seed).sample(range(len(paths)), min(max_regions, len(paths)))
    channel_rng = random.Random(seed + 4000)
    indices, selections, channel_counts = [], [], [0, 0, 0, 0]
    for region in regions:
        chosen = ([channel_rng.choice(eligible[region])]
                  if channels == "one-fixed" else eligible[region])
        for channel in chosen:
            indices.append(4 * region + channel)
            selections.append(dict(region_index=region, paths=_identity(paths[region]),
                                   channel=channel))
            channel_counts[channel] += 1
    selection = dict(version="sar-validation-selection-v1", views=selections)
    encoded = json.dumps(selection, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return dict(regions=regions, indices=indices,
                selection_sha256=hashlib.sha256(encoded).hexdigest(),
                channel_counts=channel_counts, views=len(indices), mode=channels,
                metric_version=("original-looks-one-fixed-v1" if channels == "one-fixed"
                                else "original-looks-all-eligible-v1"))


def plan_config(plan):
    """The five stable fields recorded in checkpoints and epoch history."""
    return dict(validation_channels=plan["mode"],
                validation_metric_version=plan["metric_version"],
                validation_selection_sha256=plan["selection_sha256"],
                validation_views=int(plan["views"]),
                validation_channel_counts=list(plan["channel_counts"]))
