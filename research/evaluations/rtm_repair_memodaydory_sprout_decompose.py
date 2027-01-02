"""Account for the constant component of the frozen layer-1 scores, A only."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_corroborate import SEAL, row_order
from rtm_repair_memodaydory_site_fit import _unit
from rtm_repair_memodaydory_slope_prepare import design, targets

FITTED = "c2261a901d37eca6ac722539e9a5b98c48ecc920e24a87778a11737c00e59d4c"


def explain(h, y, w, score):
    signs = np.where(y, 1.0, -1.0)
    blocks = []
    for i in range(8):
        train = np.arange(8) != i
        x = h[train].reshape(56, -1)
        b = signs[train].reshape(56)
        mean = b.mean()
        if abs(mean - 1 / 14) > 1e-12 and abs(mean + 1 / 14) > 1e-12:
            raise ValueError("Unexpected class balance")
        u, s, v = np.linalg.svd(x, full_matrices=False)
        parts = np.stack((np.full(56, mean), b - mean), axis=1)
        w2 = v.T @ ((s / (1 + s * s))[:, None] * (u.T @ parts))
        wa = float(np.abs(w2.sum(axis=1) - w[i]).max())
        projected = h[i] @ w2
        a, r = projected.T
        full = projected.sum(axis=1)
        gap = float(np.abs(full - score[i]).max())
        if max(gap, wa) > 1e-9 or not np.array_equal(full > 0, score[i] > 0):
            raise ArithmeticError("Failed to reconstruct stored layer scores")
        conflict = a * r < 0
        larger = abs(a) > abs(r)
        blocks.append(
            {
                "weightError": wa,
                "scoreError": gap,
                "aligned": int((a * mean > 0).sum()),
                "dominantAligned": int(((a * mean > 0) & larger).sum()),
                "opposed": int(conflict.sum()),
                "constantWins": int((conflict & larger).sum()),
                "smallestAdvantage": float((abs(a) - abs(r)).min()),
            }
        )
    return {
        "scenarios": blocks,
        "total": {
            key: sum(b[key] for b in blocks)
            for key in ("aligned", "dominantAligned", "opposed", "constantWins")
        },
        "errors": {
            key: max(b[key] for b in blocks) for key in ("weightError", "scoreError")
        },
    }


def audit(folder):
    ref = io.load(folder.parent / "rtm-dory2-sites-0e6fc0483" / "sites.json", SEAL)
    fitted = io.load(folder / "fit.json", FITTED)
    rows = row_order(design(984101)[1])
    if not np.array_equal(rows, fitted["rows"]):
        raise ValueError("Wrong order")
    y = targets(984101)[0].ravel()[rows]
    h = _unit(ref["states"][:8, 1].reshape(64, -1)[rows].astype(np.float64))
    return {
        "postHoc": True,
        "sites": SEAL,
        "fit": FITTED,
        **explain(h, y, fitted["weight"], fitted["late"]),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
