"""Pooled scores. Rows are truth, columns are predictions."""

import numpy as np


def confusion(truth, prediction, classes, outputs=None):
    """Count pixels; 255 is ignored in the truth only."""
    outputs = classes if outputs is None else outputs
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape or truth.dtype.kind not in "iu" or prediction.dtype.kind not in "biu":
        raise ValueError("Expected matching integer masks.")
    valid = truth != 255
    t, p = truth[valid].astype(np.int64), prediction[valid].astype(np.int64)
    if ((t < 0) | (t >= classes) | (p < 0) | (p >= outputs)).any():
        raise ValueError("Unknown class on a scored pixel.")
    return np.bincount(t * outputs + p, minlength=classes * outputs).reshape(classes, outputs)


def _counts(matrix, shape):
    m = np.asarray(matrix)
    if m.shape != shape or m.dtype.kind not in "iu" or (m < 0).any() or not m.any():
        raise ValueError(f"Expected nonempty, nonnegative integer counts of shape {shape}.")
    return m.astype(np.float64)


def flood(matrix):
    """Rows: non-flood, open flood, urban flood. Columns: background, flood."""
    m = _counts(matrix, (3, 2))
    tp = m[1:, 1].sum()
    if not m[1:].any():
        raise ValueError("No flood pixels in evaluation.")
    scores = {"flood_IoU": tp / (m[1:].sum() + m[0, 1])}
    for name, row in (("urban_recall", m[2]), ("open_recall", m[1])):
        scores[name] = row[1] / row.sum() if row.any() else None
    return scores


def land(matrix):
    """Only classes present in ground truth contribute to either macro score."""
    m = _counts(matrix, (6, 6))
    support = m.sum(1)
    keep = support > 0
    tp = np.diag(m)[keep]
    denom = (support + m.sum(0))[keep]
    return {"mIoU": np.mean(tp / (denom - tp)), "macro_F1": np.mean(2 * tp / denom)}


def winner(scores):
    """Return the one-based epoch of the first maximum."""
    values = np.asarray(list(scores), dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Provide a finite score for every epoch.")
    return int(values.argmax()) + 1
