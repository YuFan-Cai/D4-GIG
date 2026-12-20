"""Optional archive check. Read JSON records only, never load a model or run archived code."""
import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import flood, land, winner


def _read(path):
    return json.loads(path.read_bytes())


def _history(folder):
    rows = [json.loads(line) for line in (folder / "history.jsonl").read_bytes().splitlines()]
    if [r["epoch"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Epoch sequence changed for {folder.name}.")
    return rows


def _urban_matrix(counts):
    if (counts["open_pixels"], counts["urban_pixels"]) != (1914417, 199758):
        raise ValueError("Unexpected open or urban flood support.")
    m = [[counts["TN"], counts["FP"]]]
    for label in ("open", "urban"):
        n = counts[label + "_detected_pixels"]
        m.append([counts[label + "_pixels"] - n, n])
    if np.sum(m) != 16384000 or list(np.sum(m[1:], 0)) != [counts["FN"], counts["TP"]]:
        raise ValueError("Inconsistent binary and subclass counts.")
    return m


def table_v(root):
    urban = root / "02_Urban"
    otsu = root / "05_Urban_Records/Baselines/Otsu_Flood_GammaMAP_ExactReplay.json"
    yield "otsu-flood", None, flood(_urban_matrix(_read(otsu)["methods"]["gamma_map"]["test"]))
    for method in ("hsba", "siam-dwenet", "cfb-net", "fc-siam-diff", "att-y", "att-y-predictive-kl"):
        folder = {"siam-dwenet": urban / "Siam_DWENet_E55",
                  "att-y-predictive-kl": urban / "Seed42_E47"}.get(method, urban / "A100_Baselines" / method)
        report = _read(folder / "result.json")
        epoch = report.get("best_epoch")
        if method not in ("hsba", "siam-dwenet"):
            rows = _history(folder)
            counts = [row["dev"] for row in rows]
            best = winner(r["TP"] / (r["TP"] + r["FP"] + r["FN"]) for r in counts)
            if len(rows) != 100 or epoch != best or any(
                    counts[best-1][k] != report["test"][k] for k in ("TP", "FP", "FN", "TN")):
                raise ValueError(f"Model selection mismatch for {method}.")
        yield method, epoch, flood(_urban_matrix(report["test"]))


def _pooled(row):
    if "validation_mIoU" in row:
        # The posterior Attention U-Net history kept only the pooled scalar.
        return row["validation_mIoU"]
    cities = row.get("regions", row)
    g, s = (np.asarray(cities[k]["confusion_matrix"]) for k in ("Guangzhou", "Shanghai"))
    matrix = g + s
    report = row["pooled"] if "pooled" in row else row["pooled_scores"]
    if g.sum() != 24751930 or s.sum() != 27046110 or not np.array_equal(matrix, report["confusion_matrix"]):
        raise ValueError("Mismatched city confusion matrices.")
    return land(matrix)["mIoU"]


def table_vi(root):
    air = root / "03_AIR"
    records = air / "Results"
    pool = air / "Pooled_20261216/results"
    replay = _read(records / "KMeans_Replay.json")["scores"]
    matrix = sum(np.asarray(replay[k]["confusion_matrix"]) for k in ("validation", "test"))
    if not np.array_equal(matrix, _read(records / "Pooled_Baselines.json")["kmeans"]["matrix"]):
        raise ValueError("K-means replay disagrees with original pooled matrix.")
    yield "kmeans", None, land(matrix)
    for method in ("ssl4eo", "segformer", "segformer-gig", "danet", "danet-gig", "att-y", "att-y-gig"):
        gig = method.endswith("-gig")
        folder = {"segformer-gig": records / "SegFormer_GIG", "danet-gig": records / "DANet_GIG",
                  "att-y-gig": records / "AttentionUNet_GIG/MeanShape"}.get(method, pool / method)
        report = _read(folder / ("results.json" if gig else "scores.json"))
        matrix = np.asarray(report["pooled_scores" if gig else "pooled"]["confusion_matrix"])
        if matrix.sum() != 51798040 or matrix[5].sum() != 0:
            raise ValueError(f"Wrong evaluation support for {method}.")
        rows = _history(folder)
        scores = [_pooled(row) for row in rows]
        best = winner(scores)
        result = land(matrix)
        if best != report["best_epoch"] or abs(result["mIoU"] - scores[best-1]) > 1e-10:
            raise ValueError(f"Model selection mismatch for {method}.")
        if not gig and len(rows) != min(best + 20, 100):
            raise ValueError(f"Unexpected stopping point for {method}.")
        yield method, best, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for title, reader in (("V", table_v), ("VI", table_vi)):
        for method, epoch, scores in reader(args.archive):
            print(title, method, f"E{epoch}" if epoch else "-", *(f"{k}={v:.5f}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
