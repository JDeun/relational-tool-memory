"""R6876. Replace the final state and head by their inner products."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "f52a1747882842c22ee0b31faae8e7c9b30db957"
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-gramread-{label}.json"


DEST = file(6876, "cache")


def reduce_head(h, head, gain, bias, eps, cap):
    if (
        h.ndim != 2
        or not h.size
        or head.shape != (2, h.shape[1])
        or gain.shape != h.shape[1:]
        or bias.shape != (2,)
        or not eps > 0
        or not cap >= 0
    ):
        raise ValueError("Invalid terminal state")
    d = h.shape[1]
    h = h.astype(float)
    k = head.astype(float) * gain.astype(float)
    g = k @ k.T
    common = np.array([g[0, 0], g[0, 1], g[1, 1], *bias, d, eps, cap], dtype=float)
    rows = np.column_stack(((h * h).sum(-1), h @ k.T))
    if (
        not np.isfinite(rows).all()
        or not np.isfinite(common).all()
        or not (np.diag(g) > 0).all()
    ):
        raise ValueError("Nonfinite or undefined write")
    return rows, common


def report():
    import rtm_repair_riskwrite_data as prev

    records = []
    for j, name in enumerate(MODELS):
        p = io.load(prev.file(6870 + j, name), PINS[6870 + j])
        rows, common = reduce_head(
            *(p[k] for k in ("hidden", "head", "gain", "bias", "eps", "cap"))
        )
        records.append({"rows": rows, "common": common, "theta": p["internal"]})
    arrays = {k: np.stack([m[k] for m in records]) for k in records[0]}
    if (
        arrays["rows"].shape != (2, 24, 3)
        or arrays["common"].shape != (2, 8)
        or arrays["theta"].shape != (2, 2, 42)
    ):
        raise ValueError("Unexpected cache size")
    return {
        "run": 6876,
        "registration": REG,
        "sources": [PINS[6870], PINS[6871]],
        "models": MODELS,
        "layout": "Per model, three real values per question (squared norm, two head projections) and eight shared values (G00, G01, G11, biases, width, epsilon and cap). Original gate parameters for the two seeds are kept separately.",
    }, arrays


if __name__ == "__main__":
    io.save(DEST, *report())
