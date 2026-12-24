"""Post-seal replication on contexts outside the panel that selected strong X."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_repeatcheck import verify
from rtm_repair_memodaydory_sentinelscore import endpoints

REG = "973b0b3a1bcda273ee6eb9e87d5a7c1e0f19a861"
SHARED = ("base", "directX", "directZ", "rtm", "strongX")


def summarize(delta):
    d = np.asarray(delta)
    if (
        d.shape not in ((1, 8), (2, 8))
        or d.dtype.kind != "i"
        or np.max(np.abs(d.astype(float))) > 8
    ):
        raise ValueError("Expected eight context-level signed gaps per panel")
    d = d.astype(np.int64)
    net = int(d.sum())
    # Enumerate signs including zeros, so all tied cases keep their proper mass.
    signs = np.array(list(product((-1, 1), repeat=d.size)), dtype=np.int8)
    absolute = np.abs(signs @ d.ravel())
    index = np.random.default_rng(976801).integers(8, size=(8192, len(d), 8))
    sample = d[np.arange(len(d))[:, None], index].sum((1, 2))
    result = {
        "net": net,
        "counts": [int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
        "omit": [net - int(d.max()), net - int(d.min())],
        "p": float(np.mean(absolute >= abs(net))),
        "ci": np.quantile(sample, [0.025, 0.975]).tolist(),
    }
    if not verify(d, result):
        raise ValueError("Independent context check failed")
    return result


def costs(raw, by_batch, direct, candidate):
    ns = raw["ns"]
    if by_batch.shape != ns.shape or ns.shape != ({7: 9, 10: 13}[candidate], 8):
        raise ValueError("Inconsistent timing data")
    seconds = ns.sum(1) / 1e9
    hits = by_batch.sum(1)

    # i and j receive the same eight examples in each paired timing batch.
    def ratio(i, j, exclude):
        use = np.arange(8) != exclude
        hi, hj = int(by_batch[i, use].sum()), int(by_batch[j, use].sum())
        if min(hi, hj) == 0:
            return None
        return (int(ns[i, use].sum()) * hj) / (int(ns[j, use].sum()) * hi)

    result = {}
    for i, j in ((3, 4), (3, direct), (candidate, direct)):
        omission = [ratio(i, j, k) for k in range(8)]
        valid = [x for x in omission if x is not None]
        full = ratio(i, j, -1)
        if full is not None:
            np.testing.assert_allclose(
                full,
                (seconds[i] / hits[i]) / (seconds[j] / hits[j]),
                rtol=1e-12,
                atol=0,
            )
        result[f"{i}/{j}"] = {
            "full": full,
            "values": omission,
            "range": [min(valid), max(valid)] if valid else None,
        }
    p95 = np.quantile(ns, 0.95, axis=1) / 1e9
    ordered = np.sort(ns, axis=1).astype(float)
    np.testing.assert_allclose(
        p95, (7 * ordered[:, 6] + 13 * ordered[:, 7]) / 20e9, rtol=1e-12, atol=0
    )
    return {"fixedDirect": direct, "p95Seconds": p95.tolist(), "perHitRatio": result}


def differences(good, yes, layout, direct, candidate):
    """Descriptive comparison only, separate from the registered tests."""
    contrast = yes[..., 0] != yes[..., 1]
    mask = np.stack([contrast, ~contrast])
    language = np.stack([layout % 2 == 0, layout % 2 == 1])

    def breakdown(x):
        return [[int(x[lang & kind].sum()) for kind in mask] for lang in language]

    a, b = good[direct], good[candidate]
    fixed = int(a[~contrast].sum()) - int(b[~contrast].sum())
    change = int(a[contrast].sum()) - int(b[contrast].sum())
    return {
        "order": "Rows EN/KO, columns conflict/invariant, best direct compared to candidate RTM",
        "direct": breakdown(a),
        "candidate": breakdown(b),
        "corrected": breakdown(a & ~b),
        "harmed": breakdown(~a & b),
        "directMinusCandidateAtZeroOrAllSources": [
            (fixed - change) / 2,
            (fixed + change) / 2,
        ],
    }


def panel(folder, digest, second):
    if second:
        from rtm_repair_memodaydory_twostate_prepare import design

        name, candidate = "twostate.json", 10
    else:
        from rtm_repair_memodaydory_focuspanel import design

        name, candidate = "panel.json", 7
    if not (folder / name).is_file():
        raise ValueError("Wrong panel order")
    arms, scores, yes, _ = endpoints(folder, digest)
    if tuple(arms[:5]) != SHARED or len(arms) != (13 if second else 9):
        raise ValueError("Unexpected comparison")
    primary = json.loads((folder / "scores.json").read_text())
    raw = io.load(folder / name, digest)
    good = (scores > 0) == yes
    by_batch = good.sum((2, 3))
    layout = design()[1]
    by_context = (
        good.reshape(len(arms), 32, 2)[:, np.argsort(layout.ravel())]
        .reshape(len(arms), 8, 8)
        .sum(2)
    )
    np.testing.assert_array_equal(by_context.sum(1), primary["hits"])
    np.testing.assert_array_equal(by_batch.sum(1), primary["hits"])
    # Independent accumulation by row rather than a reshape in sorted order.
    for i in range(8):
        np.testing.assert_array_equal(
            by_context[:, i], good[:, layout // 4 == i].sum((1, 2))
        )
    resource = costs(raw, by_batch, primary["bestDirect"], candidate)
    if second:
        np.testing.assert_allclose(
            resource["p95Seconds"], primary["p95Seconds"], rtol=1e-12, atol=0
        )
    return {
        "source": digest,
        "arms": list(arms),
        "perContext": by_context.tolist(),
        "batchHits": by_batch.tolist(),
        "resource": resource,
        "exploratory": differences(good, yes, layout, primary["bestDirect"], candidate),
    }


def report(records):
    if len(records) not in (1, 2):
        raise ValueError("One first study or two ordered studies expected")
    by_context = np.stack([np.asarray(r["perContext"][:5]) for r in records])
    gaps = by_context[:, 3] - by_context[:, 4]
    return {
        "registration": REG,
        "panels": records,
        "shared": list(SHARED),
        "commonHits": by_context.sum((0, 2)).tolist(),
        "contrast": "Prior RTM minus prior strong direct X. Context wins/ties/losses. Omit endpoints and CI in net answers. Costs are seconds per correct answer ratios in each separate study.",
        "available": len(records) * 64,
        "contexts": gaps.tolist(),
        "stats": summarize(gaps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("focus", type=Path)
    parser.add_argument("focus_digest")
    parser.add_argument("--second", nargs=2)
    a = parser.parse_args()
    records = [panel(a.focus, a.focus_digest, False)]
    if a.second:
        records.append(panel(Path(a.second[0]), a.second[1], True))
    print(json.dumps(report(records), sort_keys=True, allow_nan=False))
