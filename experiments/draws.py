"""Generate image-independent Beta split ratios. This module never loads a model."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch


def ratios(size, seed, single=False, device="cuda:0"):
    """Return one 2+2 split, or a 3+1 split followed by ten 2+1 draws."""
    shapes = [(2., 2.)] if single else [(3., 1.)] + [(2., 1.)] * 10
    fields = []
    for index, concentrations in enumerate(shapes):
        generator = torch.Generator(device=device).manual_seed(seed + index * 1_000_003)
        a, b = (torch._standard_gamma(torch.full((1, 1, size, size), k, device=device,
                                                 dtype=torch.float64), generator=generator)
                for k in concentrations)
        fields.append((a / (a + b))[0, 0].cpu().numpy())
    return np.stack(fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True, help="Side length of the square image")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--single", action="store_true", help="Generate the single 2+2 split")
    parser.add_argument("--output", type=Path, required=True, help="New local .npy file")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.size <= 0 or args.output.suffix.lower() != ".npy":
        parser.error("Use a positive side length and a .npy output.")
    fields = ratios(args.size, args.seed, args.single, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.save(stream, fields, allow_pickle=False)
    print(f"PyTorch {torch.__version__} on {args.device}, FP64 split ratios {fields.shape}")
    print("SHA-256 of little-endian FP64 values", sha256(fields.astype("<f8", copy=False).tobytes()).hexdigest())


if __name__ == "__main__":
    main()
