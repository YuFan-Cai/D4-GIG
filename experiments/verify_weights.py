"""Verify local model files using the repository manifests, without loading models."""
import argparse
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(manifest, directory, expected):
    entries = manifest.read_text(encoding="ascii").splitlines()
    if len(entries) != expected:
        raise ValueError(f"Expected {expected} entries in {manifest.name}.")
    checked = set()
    for entry in entries:
        digest, name = entry.split()
        path = (directory / name).resolve(strict=True)
        if directory.resolve() not in path.parents or path in checked or path.suffix != ".pth":
            raise ValueError(f"Unexpected path in manifest {name}")
        checksum = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        checked.add(path)
        print("OK", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifiers", type=Path, help="Folder with all eight segmentation classifiers")
    args = parser.parse_args()
    check(ROOT / "weights/SHA256SUMS", ROOT, 5)
    if args.classifiers:
        check(ROOT / "experiments/segmentation/SHA256SUMS", args.classifiers, 8)


if __name__ == "__main__":
    main()
