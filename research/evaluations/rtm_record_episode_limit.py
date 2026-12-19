"""R1031. Certify the best possible monotone shrinkage of a fixed episode gate."""

import json

import numpy as np
import rtm_monotone_limit as iso
import rtm_record_early_reuse as early
import torch

b, pairs, digest = early.b, early.pairs, early.digest
SOURCE = "3b11246934fd072332aa80059f805b32eb3c5b1a85160de75e5aef8c4bbb59c2"


def bound(p, y, d, r, losses):
    base = p["apply"].ravel()
    direction = p["conditional"].ravel() - base
    residual = y.ravel() - base
    best = min(losses, key=losses.get)
    for name, z in p.items():
        np.testing.assert_allclose(
            ((y - z) ** 2).mean(), losses[name], rtol=0, atol=1e-12
        )

    def summarise(weight, gap):
        loss = float(((residual - direction * weight) ** 2).mean())
        gain = losses[best] - loss + gap
        return {
            "levels": len(np.unique(weight)),
            "brier": loss,
            "gap": gap,
            "gainUpper": gain,
            "ruledOut": gain < 0.0005,
        }

    ideal = np.divide(
        residual, direction, out=np.zeros_like(residual), where=direction != 0
    ).clip(0, 1)
    perfect = summarise(ideal, 0.0)
    results = {}
    for k, x in (
        ("end", d),
        ("returned", r),
        ("rapid", 1 - early.shrink(d, 4)),
        ("short", 1 - early.shrink(d, 1)),
        ("joint", 1 - early.shrink(r, 4)),
    ):
        # Larger evidence must not increase the record discount.
        weights, gap = iso.solve(-x.ravel(), direction, residual)
        row = summarise(weights, gap)
        assert perfect["brier"] <= row["brier"] + 1e-12
        assert (
            row["brier"]
            <= min(
                losses["apply"],
                losses["conditional"],
                losses["half"],
                losses[k] if k in ("rapid", "short", "joint") else 1.0,
            )
            + 1e-12
        )
        results[k] = row
    return {
        "best": best,
        "bestLoss": losses[best],
        "unrestricted": perfect,
        "bounds": results,
        "allBelow": all(v["ruledOut"] for v in results.values()),
    }


def report():
    iso.check()
    doc = b.fresh.read(early.PATH)
    ref = json.loads((pairs.root / "rtm-autoresearch-1030-early.json").read_bytes())
    assert digest(doc) == ref["forecasts"] == SOURCE
    _, p, _, _, rates, y, _, key = pairs.inputs()
    assert key == early.task.PRIOR
    raw = b.fresh.read(early.episode.PATH)
    assert digest(raw) == pairs.SOURCE
    row = raw["outputs"]["conditional"]
    data, old = pairs.cal.task.load()
    _, h = pairs.cal.training(old)
    state = (
        torch.tensor(data["held"]["x"], dtype=torch.float64).reshape(
            2, 4, 8, 2, 64, 2, 4, 2
        )
        * 2
    )
    x, _ = early.episode.features(state, h, "conditional")
    d = (x @ torch.tensor(row["second"]["coef"], dtype=torch.float64)).sigmoid().numpy()
    early.expand(p, doc["pairs"])
    a = bound(p, y, d, rates["conditional"], ref["pairs"]["brier"])
    _, mixed = early.episode.existing()
    for k, v in raw["outputs"].items():
        if k != "single":
            mixed[k] = np.asarray(v["tool"])
            mixed[k + "_reuse"] = np.asarray(v["reuse"])
    early.expand(mixed, doc["mixed"])
    target, _ = early.prior.targets()
    c = bound(
        mixed, target, np.array(row["d"]), np.array(row["r"]), ref["mixed"]["brier"]
    )
    return {
        "run": 1031,
        "forecasts": SOURCE,
        "newTargets": 0,
        "heldTargets": 12288,
        "pairs": a,
        "mixed": c,
        "exhaustiveChecks": 128,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
