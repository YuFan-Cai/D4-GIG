"""Estimate backscatter from linear power, dB, a complex band or an I/Q pair."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch

from d4gig import D4GIG


def read_intensity(path, band=1, unit="linear"):
    """Read linear SAR intensity. For iq, band and band + 1 hold I and Q."""
    if unit not in ("linear", "db", "slc", "iq"):
        raise ValueError("Unknown input unit. Choose linear, db, slc or iq.")
    with rasterio.open(path) as src:
        last = band + (unit == "iq")
        if band < 1 or last > src.count:
            raise ValueError(f"Requested band range {band}–{last} in a {src.count}-band image.")
        samples = src.read([band, last] if unit == "iq" else band, masked=True)
        profile = src.profile
    pixels = samples.data
    valid = ~np.ma.getmaskarray(samples) & np.isfinite(pixels)
    if (unit == "slc") != np.iscomplexobj(pixels):
        raise ValueError("Use slc for a complex band, or iq for two real I and Q bands.")
    intensity = np.full(pixels.shape[-2:], np.nan, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if unit == "iq":
            valid = valid.all(axis=0)
            i, q = pixels[:, valid].astype(np.float64)
            intensity[valid] = i * i + q * q
        elif unit == "db":
            intensity[valid] = np.power(10.0, pixels[valid].astype(np.float64) / 10.0)
        elif unit == "slc":
            intensity[valid] = np.abs(pixels[valid].astype(np.complex128)) ** 2
        else:
            intensity[valid] = pixels[valid]
    valid &= np.isfinite(intensity) & (intensity > 0)
    intensity[~valid] = np.nan
    return intensity, valid, profile


def write_intensity(path, image, profile):
    """Save one linear float32 band on the input raster grid."""
    profile = {
        "driver": "GTiff", "width": profile["width"], "height": profile["height"],
        "crs": profile["crs"], "transform": profile["transform"], "count": 1,
        "dtype": "float32", "nodata": np.nan, "compress": "deflate",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(image, 1)
        dst.set_band_description(1, "D4-GIG posterior mean (linear intensity)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="Output GeoTIFF in linear intensity units")
    parser.add_argument("--preset", choices=("urbansar", "air"), default="urbansar")
    parser.add_argument("--input-unit", choices=("linear", "db", "slc", "iq"), default="linear")
    parser.add_argument("--band", type=int, default=1,
                        help="One-based band. For iq the following band must contain Q.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--seed", type=int, default=16042)
    parser.add_argument("--checkpoint", type=Path, help="Optional custom backbone")
    parser.add_argument("--head", type=Path, help="Head paired with the custom backbone")
    parser.add_argument("--parameters", type=Path, help="Also save prior, post and valid to an NPZ")
    args = parser.parse_args()
    destinations = [args.output.resolve()]
    if args.parameters:
        if args.parameters.suffix.lower() != ".npz":
            parser.error("--parameters needs an .npz path")
        destinations.append(args.parameters.resolve())
    if args.input.resolve() in destinations or len(set(destinations)) != len(destinations):
        parser.error("The input, output and optional NPZ need distinct paths")
    if min(args.band, args.threads) < 1:
        parser.error("--band and --threads must be positive")
    if (args.checkpoint is None) != (args.head is None):
        parser.error("Supply --checkpoint and --head together")
    torch.set_num_threads(args.threads)
    image, valid, profile = read_intensity(args.input, args.band, args.input_unit)
    model = D4GIG(args.preset, device=args.device, checkpoint=args.checkpoint, head=args.head)
    result = model.predict(image, valid, seed=args.seed)
    write_intensity(args.output, result["mmse"], profile)
    if args.parameters:
        args.parameters.parent.mkdir(parents=True, exist_ok=True)
        with args.parameters.open("wb") as out:
            np.savez_compressed(out, prior=result["prior"], post=result["post"],
                                valid=result["valid"], looks=model.looks)
    print(f"Saved {args.output} ({image.shape[1]} × {image.shape[0]}, "
          f"{result['valid'].sum()} valid pixels, L={model.looks:g})")


if __name__ == "__main__":
    main()
