"""Recompute Table IV from the fixed UrbanSARFloods inputs."""

import argparse
from pathlib import Path
from statistics import mean

from .metrics import (checker_percent, crop, gamma_ks, ris_percent,
                      texture_errors, texture_windows)
from .rgpi import run_rgpi
from .scenes import SCENES, external_estimate, observation


def summary(pairs, windows):
    if len(windows) != len(pairs):
        raise ValueError("Expected one set of windows per image pair")
    ks, ris, checker, errors = [], [], [], []
    for (observed, estimate), selected in zip(pairs, windows):
        ratio = observed / estimate
        if not (ratio.min() > 0 and ratio.max() < float("inf")):
            raise ValueError("The intensity ratio must be finite and positive")
        ks.append(gamma_ks(ratio))
        ris.append(abs(ris_percent(ratio)))
        checker.append(checker_percent(estimate))
        errors.extend(texture_errors(estimate, selected))
    return mean(ks), mean(ris), mean(errors), mean(checker)


def load_ratios(path):
    import numpy as np

    ratios = np.load(path, allow_pickle=False)
    if (not isinstance(ratios, np.ndarray) or ratios.dtype != np.float64
            or ratios.shape != (11, 512, 512)
            or not ((ratios > 0) & (ratios < 1)).all()):
        raise ValueError("Table IV needs eleven 512 x 512 float64 split ratios in (0, 1)")
    return ratios


def make_estimator(device, ratios_path):
    import torch
    from d4gig.api import WEIGHTS
    from experiments.d4_inference import load_predictor, predict

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ratios = None if ratios_path is None else load_ratios(ratios_path)
    root = WEIGHTS / "urbansar"
    model = load_predictor(root / "backbone.pth", device, root / "head.pth")
    if ratios is None:
        print("Using the current PyTorch random stream. See --ratios for paper replay.", flush=True)
    else:
        print("Using eleven supplied FP64 split fields for every scene.", flush=True)
    return lambda image: predict(model, image, seed=16042, split_ratios=ratios)["mmse"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", "--data-root", required=True, type=Path, help="UrbanSARFloods data root")
    parser.add_argument("--device", default="auto", help="auto, cuda:0 or cpu")
    parser.add_argument("--ratios", type=Path, help="Optional FP64 Beta draws from draws.py")
    parser.add_argument("--rgpi-dir", type=Path, help="Folder with the original RGPI.p and pro.p")
    parser.add_argument("--matlab", default="matlab", help="MATLAB executable name or absolute path")
    parser.add_argument("--show-windows", action="store_true", help="Print selected tile coordinates")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true", help="Check dB bands and windows only")
    mode.add_argument("--estimates", type=Path, help="Score external estimates instead of D4-GIG")
    parser.add_argument("--filename", help="Use SCENE/NAME.tif beneath --estimates")
    args = parser.parse_args()
    if args.filename and (not args.estimates or Path(args.filename).name != args.filename):
        parser.error("--filename needs --estimates and a single file name")
    if args.ratios and (args.estimates or args.check_inputs):
        parser.error("--ratios applies only to D4-GIG inference")

    cases, windows = [], []
    for scene in SCENES:
        image, grid = observation(args.raw, scene)
        selected = texture_windows(crop(image))
        cases.append((scene, image, grid))
        windows.append(selected)
        print(f"{scene.name:<24} {len(selected):2} windows")
        if args.show_windows:
            print("  (row, col) on 512 x 512 tile:", [(y + 16, x + 16) for y, x, _ in selected])
    count = sum(map(len, windows))
    if count != 344:
        raise ValueError(f"Expected 344 eligible texture windows, found {count}")
    print(f"Verified {len(cases)} inputs and {count} windows", flush=True)
    if args.check_inputs:
        return

    pairs = []
    infer = make_estimator(args.device, args.ratios) if args.estimates is None else None
    for scene, image, grid in cases:
        if args.estimates is None:
            estimate = infer(image)
        else:
            path = (args.estimates / scene.name / args.filename if args.filename
                    else args.estimates / (scene.name + ".tif"))
            estimate = external_estimate(path, grid)
        pairs.append((crop(image), crop(estimate)))
    del infer
    ks, ris, cv, checker = summary(pairs, windows)
    print("D4-GIG-AUG-LH" if args.estimates is None else "External estimates")
    if args.rgpi_dir is not None:
        print(f"KS {ks:.5f}   |RIS| {ris:.3f}%   CV-MAE {cv:.5f}   Checker {checker:.5f}%")
        print("Computing RGPI in MATLAB...", flush=True)
        rgpi_text = f"{mean(run_rgpi(args.rgpi_dir, args.matlab, pairs)):+.5f}"
    else:
        print("RGPI skipped. Supply --rgpi-dir and MATLAB to compute all five metrics.")
        rgpi_text = "N/A"
    print("      KS   |RIS| (%)      RGPI    CV-MAE   Checker (%)")
    print(f"{ks:8.5f}   {ris:9.3f}  {rgpi_text:>8}   {cv:7.5f}     {checker:9.5f}")


if __name__ == "__main__":
    main()
