"""Score frozen bits with exact integer weighting for each permutation subset."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_weave_permute as study


def read_panel(folder):
    source, seal = study.read(folder.parent / study.SOURCE)
    p = folder / "predictions.json"
    if (folder / "outputs.sha256").read_text() != study.trial.io.sha(
        p
    ) + "  predictions.json\n":
        raise ValueError("Unsealed panel")
    doc = json.loads(p.read_text())
    a = np.array([list(s) for s in doc["bits"]]) == "1"
    a = a.reshape(2, 8, 4, 24, 120)
    if (
        doc != study.record(a, seal)
        or not np.array_equal(a[..., 0], study.identity(source))
        or not np.array_equal(a[:, :, 0], a[:, :, 3])
    ):
        raise ValueError("Unexpected predictions")
    return a


def masks(y):
    if y.dtype != np.bool_ or y.shape != (8, 6, 2):
        raise ValueError("Bad observations")
    row = np.arange(192)
    item = row // 4 % 6
    slot = np.arange(5)[None, :]
    index = slot + (slot >= item[:, None])
    a = y[row[:, None] // 24, index, row[:, None] % 2]
    b = y[row[:, None] // 24, index, 1 - row[:, None] % 2]
    order = np.array(study.ORDER)
    within = (a[:, order] == a[:, None, :]).all(-1)
    differs = (b[:, order] != b[:, None, :]).any(-1)
    return {"all": np.ones_like(within), "within": within}, differs


def summarize(a, target, mask, differs):
    # For k same-setting positives, k!(5-k)! permutations are allowed.
    # Each possible denominator divides 120.
    n = mask.sum(-1)
    if (n == 0).any() or (120 % n != 0).any() or not mask[:, 0].all():
        raise ValueError("Bad subset")
    hit = a == target[:, None]
    changed = (a != a[:, :1]) & mask
    if (changed & ~differs).any():
        raise ArithmeticError("Identical inputs should yield identical calls")
    delta = 120 * hit[:, 0] - (mask & hit).sum(-1) * (120 // n)
    by_tool = delta.reshape(8, 24).sum(-1)
    raw = int(hit[:, 0].sum())
    return {
        "original": raw,
        "meanHits": raw - int(delta.sum()) / 120,
        "delta120": int(delta.sum()),
        "byTool120": by_tool.tolist(),
        "omit120": (delta.sum() - by_tool).tolist(),
        "mutableRows": int((differs & mask).any(-1).sum()),
        "flippedRows": int(changed.any(-1).sum()),
        "hurtRows": int((delta < 0).sum()),
        "helpedRows": int((delta > 0).sum()),
    }


def score(bits, y):
    if bits.dtype != np.bool_ or bits.shape != (2, 8, 4, 24, 120):
        raise ValueError("Bad dimensions")
    subsets, differs = masks(y)
    target = np.repeat(y[:, :, None, :], 2, axis=2).reshape(-1)
    report = []
    for seed, block in zip(study.trial.SEEDS, bits, strict=True):
        for name, mask in subsets.items():
            detail = {
                k: summarize(block[:, j].reshape(192, 120), target, mask, differs)
                for j, k in enumerate(study.ARMS)
            }

            def gains(k, detail=detail):
                s = detail[k]
                return np.array([s["delta120"]] + s["omit120"])

            diff = gains("positive") - np.maximum(
                0, np.maximum(gains("fixed"), gains("refit"))
            )
            report.append(
                {
                    "seed": seed,
                    "subset": name,
                    "arms": detail,
                    "margin120": diff.tolist(),
                    "pass": bool((diff > 0).all()),
                }
            )
    return {
        "registration": study.REG,
        "trainOnly": True,
        "scale": 120,
        "panels": report,
        "criterion": all(r["pass"] for r in report),
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(
        json.dumps(
            score(read_panel(folder), study.trial.labels(folder.parent)),
            sort_keys=True,
            allow_nan=False,
        )
    )
