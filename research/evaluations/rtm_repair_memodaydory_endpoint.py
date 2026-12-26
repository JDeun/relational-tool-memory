"""Compare one-row continuation with matched and direction-only direct exits."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_witness as prior

SOURCE = "d497f9da2cc873dfb0fc23655541b26845228ffb60f46ee8f2de9b3e116952b3"
META = {
    "registration": "efa6eef5addde4988a0d9c117f5b29db97fdac83",
    "witness": SOURCE,
    "threshold": 0.25,
    "continuations": [2, 8],
    "decisions": ["full", "oneRow", "matched", "bothCertain", "independent", "always"],
    "primary": [2, "independent"],
}


def masks(o, chosen):
    if (
        o.ndim != 2
        or not len(o)
        or o.shape[1] != 2
        or o.dtype != np.float64
        or not np.isfinite(o).all()
        or chosen.shape != (len(o),)
        or chosen.dtype != np.int8
        or not np.isin(chosen, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid held orientation")
    strong = np.abs(o) >= 0.25
    both = strong.all(axis=1, keepdims=True)
    active = chosen[:, None] >= 0
    if (active & ~both).any():
        raise ValueError("The agreed subset needs two confident orientations")
    return np.stack(
        [
            np.zeros_like(strong),
            active & (np.arange(2) != chosen[:, None]),
            np.broadcast_to(active, o.shape),
            np.broadcast_to(both, o.shape),
            strong,
            np.ones_like(strong),
        ]
    )


def simulate(o, chosen, one, full, widths):
    n = len(o)
    if (
        n % 4
        or one.shape != (2, n, 2)
        or one.dtype != bool
        or full.shape != (2, n, 2)
        or full.dtype != np.float32
        or not np.isfinite(full).all()
        or widths.shape != (n // 4, 8)
        or widths.dtype != np.int64
        or not ((widths > 0) & (widths <= 2**20)).all()
    ):
        raise ValueError("Invalid recorded endpoints")
    stop = masks(o, chosen)
    pred = np.empty((2, len(stop), n, 2), bool)
    for j, mask in enumerate(stop):
        if j == 1:
            pred[:, 1] = one
            continue
        pred[:, j, mask] = o[mask] > 0
        pred[:, j, ~mask] = full[:, ~mask] > 0
    counts = (~stop).reshape(len(stop), n // 4, 8).sum(-1)
    cost = widths.max(axis=1) * (43 * 8 + 9 * counts)
    return {"pred": pred, "stop": stop, "counts": counts, "tokenLayers": cost}


def sources():
    folder = io.ROOT / "rtm-dory2-witness-4a0b9b96e"
    raw = io.load(folder / "witness.json", SOURCE)
    _, ref, probe, full, widths = prior.base.inputs()
    if not np.array_equal(ref, raw["ref"]):
        raise ValueError("Wrong correspondence")
    return raw, ref, probe, full, widths


def capture():
    raw, ref, _, full, widths = sources()
    return {
        "ref": ref,
        **simulate(
            raw["orientation"], raw["chosen"][2], raw["pred"][:, 2], full, widths
        ),
    }


def verify(archive, source, probe, full, widths):
    """Derive all six decisions independently, including the two old controls."""
    n = full.shape[1]
    if (
        archive["pred"].dtype != bool
        or archive["stop"].dtype != bool
        or archive["counts"].dtype != np.int64
        or archive["tokenLayers"].dtype != np.int64
        or archive["pred"].shape != (2, 6, n, 2)
        or archive["stop"].shape != (6, n, 2)
        or archive["counts"].shape != (6, n // 4)
        or archive["tokenLayers"].shape != (6, n // 4)
    ):
        raise ValueError("Unexpected record shape")
    for b in range(n // 4):
        sizes = [0] * 6
        for i in range(b * 4, b * 4 + 4):
            a, c = source["orientation"][i]
            s, t = probe[i]
            z = source["z"][i]
            first = abs(s) > abs(t)
            both = min(abs(a), abs(c)) >= 0.25
            same = (a > 0) == (c > 0)
            ok = (
                abs(z) >= 0.25
                and both
                and abs(s) != abs(t)
                and same == (z < 0)
                and ((a > 0) == (s > 0) if first else (c > 0) == (t > 0))
            )
            kept = int(not first)
            for k, e in enumerate((a, c)):
                flags = (False, ok and k != kept, ok, both, abs(e) >= 0.25, True)
                for j, stop in enumerate(flags):
                    if stop != archive["stop"][j, i, k]:
                        raise ValueError("Inconsistent exit mask")
                    if not stop:
                        sizes[j] += 1
                    for r in range(2):
                        bit = full[r, i, k] > 0
                        if j == 1 and stop:
                            bit = (full[r, i, kept] > 0) != (z > 0)
                        elif stop:
                            bit = e > 0
                        if archive["pred"][r, j, i, k] != bit:
                            raise ValueError("Invalid reconstructed answer")
        for j, rows in enumerate(sizes):
            total = max(widths[b]) * sum(8 if h <= 42 else rows for h in range(52))
            if archive["counts"][j, b] != rows or archive["tokenLayers"][j, b] != total:
                raise ValueError("Mismatch in layer accounting")
    return True


def metrics(pred, yes, mask):
    correct = pred[:, :, mask] == yes[mask]
    ref = correct[:, :1]
    return {
        "hits": correct.sum((2, 3)).tolist(),
        "both": correct.all(-1).sum(-1).tolist(),
        "fixed": (correct & ~ref).sum((2, 3)).tolist(),
        "lost": (ref & ~correct).sum((2, 3)).tolist(),
    }


def score(folder, seal):
    path = folder / "endpoint.json"
    out = io.load(path, seal)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Invalid source")
    raw, ref, p, full, widths = sources()
    if not np.array_equal(out["ref"], ref) or not verify(out, raw, p, full, widths):
        raise ValueError("Bad verification")
    yes = np.concatenate(
        [
            prior.base.targets(seed)[0].reshape(32, 2)
            for _, seed, _ in prior.base.SOURCES
        ]
    )
    pred = out["pred"]
    report = metrics(pred, yes, ref[:, 3] >= 0)
    left = [metrics(pred, yes, ref[:, 3] != j) for j in range(24)]

    def delta(k):
        cs = np.array([r[k] for r in left])
        return (cs[:, 0, 4] - cs[:, 1, 1]).tolist()

    cost = out["tokenLayers"].sum(axis=1)
    hit = report["hits"]
    return {
        "seal": seal,
        "all": report,
        "omitted": out["stop"].sum(axis=(1, 2)).tolist(),
        "rows": out["counts"].tolist(),
        "tokenLayers": cost.tolist(),
        "withoutOne": left,
        "directVsRuleWithoutOne": {k: delta(k) for k in ("hits", "both")},
        "panel": [metrics(pred, yes, ref[:, 0] == i) for i in range(3)],
        "matchedDisagreement": (pred[:, 1] != pred[:, 2]).sum((1, 2)).tolist(),
        "remainingRuleDifference": (pred[0] != pred[1]).sum((1, 2)).tolist(),
        "directAtLeastAsAccurateAndLessWork": bool(
            hit[0][4] >= hit[1][1] and cost[4] < cost[1]
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seal")
    args = p.parse_args()
    if args.seal:
        print(
            json.dumps(score(args.folder, args.seal), allow_nan=False, sort_keys=True)
        )
    else:
        io.save(args.folder / "endpoint.json", META, capture())
