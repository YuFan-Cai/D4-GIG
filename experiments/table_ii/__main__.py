"""Evaluate the four synthetic columns in Table II."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from ..d4_inference import load_predictor, predict
from . import score
from .fixtures import SECTIONS, fixtures

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "urbansar"
NAMES = dict(zip(SECTIONS, ("constant_rel_rmse", "step_jump_error", "three_laws_js", "varying_cv_js")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--variant", choices=("base", "aug", "lh"), default="lh")
    parser.add_argument("--checkpoint", type=Path, help="Optional replacement E30 backbone.")
    parser.add_argument("--head", type=Path, help="A matching head for lh only.")
    parser.add_argument("--section", choices=SECTIONS, action="append")
    parser.add_argument("--ratios-dir", type=Path,
                        help="Directory containing ratios_SIZE_16042_COUNT.npy generated with draws.py.")
    args = parser.parse_args()
    if args.variant != "lh" and args.head is not None:
        parser.error("Single-split variants have no head.")
    if args.variant == "lh" and bool(args.head) != bool(args.checkpoint):
        parser.error("Set both custom weight paths or neither.")
    head = (args.head or WEIGHTS / "head.pth") if args.variant == "lh" else None
    backbone = "base_e30.pth" if args.variant == "base" else "backbone.pth"
    engine = load_predictor(args.checkpoint or WEIGHTS / backbone, args.device, head)
    for section in args.section or SECTIONS:
        values = []
        ratios = None
        if args.ratios_dir:
            size = 320 if section == "1.2" else 144
            count = 11 if head else 1
            ratios = np.load(args.ratios_dir / f"ratios_{size}_16042_{count}.npy", allow_pickle=False)
        for sample in fixtures(section):
            result = predict(engine, sample["observed"], seed=16042, split_ratios=ratios)
            values.append(score(section, sample, result))
        print(json.dumps(dict(variant=args.variant, section=section, metric=NAMES[section],
                              splits="saved" if ratios is not None else "runtime",
                              count=len(values), value=mean(values)), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
