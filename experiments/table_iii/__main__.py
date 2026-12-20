"""Recompute one D4-GIG row of Table III from UrbanSARFloods tiles."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from d4gig.api import WEIGHTS
from experiments.d4_inference import load_predictor, predict
from .data import BANDS, DIAGNOSTICS, WINDOWS, read_image
from .density import density_rmse
from .diagnostics import diagnostics


def score_density(engine, root, seed, ratios, weihui_ratios):
    values = defaultdict(list)
    for cover, scene in WINDOWS:
        for pol in BANDS:
            image, valid = read_image(root / scene, pol)
            # The paper retained the earlier Weihui split in both single-split rows.
            special = engine[1] is None and "Weihui" in scene
            result = predict(engine, image, valid, 3000042 if special else seed,
                             split_ratios=weihui_ratios if special else ratios)
            score = density_rmse(image, valid, result)
            values[pol, cover].append(score)
            print(f"{Path(scene).stem} {pol} {cover}  {score:.8f}", flush=True)
    print("Density RMSE (10^-3)")
    for pol in BANDS:
        for cover in ("single", "mixed"):
            print(f"  {pol} {cover:<6}  {mean(values[pol, cover]):.8f}")


def score_diagnostics(engine, root, seed, ratios):
    scores, errors = [], []
    for scene in DIAGNOSTICS:
        for pol in BANDS:
            image, valid = read_image(root / scene, pol, diagnostic=True)
            result = predict(engine, image, valid, seed, split_ratios=ratios)
            js, rho, checker, patch_errors = diagnostics(image, valid, result)
            scores.append((js, rho, checker))
            errors.extend(patch_errors)
            print(f"{Path(scene).stem} {pol}  JS {js:.8f}  |rho| {rho:.8f}"
                  f"  Checker (%) {checker:.8f}  patches {len(patch_errors)}", flush=True)
    if len(errors) != 125:
        raise ValueError(f"Expected 125 eligible texture patches, found {len(errors)}. Check inputs.")
    print("Reconstruction diagnostics")
    for name, values in zip(("JS", "|rho|", "Checker (%)", "CV-MAE"), (*zip(*scores), errors)):
        print(f"  {name:<11}  {mean(values):.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="UrbanSARFloods raw directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--section", choices=("both", "density", "diagnostics"), default="both")
    parser.add_argument("--single", action="store_true", help="Use only the backbone, with a 2+2 split")
    parser.add_argument("--checkpoint", type=Path, help="Alternate E30 backbone for --single")
    parser.add_argument("--ratios", type=Path, help="Optional FP64 Beta draws from draws.py")
    parser.add_argument("--weihui-ratios", type=Path, help="Weihui 2+2 draws for single-split density")
    args = parser.parse_args()
    if args.checkpoint is not None and not args.single:
        parser.error("Use --single with an alternate backbone.")
    single_density = args.single and args.section != "diagnostics"
    if args.weihui_ratios and not single_density:
        parser.error("--weihui-ratios is only used for single-split density.")
    if single_density and bool(args.ratios) != bool(args.weihui_ratios):
        parser.error("For single-split density, supply both --ratios and --weihui-ratios or neither.")
    weights = WEIGHTS / "urbansar"
    checkpoint = args.checkpoint or weights / "backbone.pth"
    engine = load_predictor(checkpoint, args.device, None if args.single else weights / "head.pth")
    seed = 16042 if args.single else 317091
    ratios = np.load(args.ratios, allow_pickle=False) if args.ratios else None
    weihui = np.load(args.weihui_ratios, allow_pickle=False) if args.weihui_ratios else None
    source = f"Split seed {seed}" if ratios is None else "Supplied split ratios"
    if single_density and ratios is None:
        source += " (Weihui seed 3000042)"
    print(f"{source} | device {args.device} | held-out looks {2 if args.single else 1}")
    if args.section in ("both", "density"):
        score_density(engine, args.data_root, seed, ratios, weihui)
    if args.section in ("both", "diagnostics"):
        score_diagnostics(engine, args.data_root, seed, ratios)


if __name__ == "__main__":
    main()
