"""R1813. Decompose forecast direction and amplitude using paired squared risks."""

import json

import numpy as np
import rtm_trust_receipt_break_even as study
import torch

seal, score, data = study.seal, study.score, study.data
SOURCE = "c281fb282d4f47ff5c9f7f279e63a9ca473293ed88be736c485909f32851ceda"
KEYS = {"B": "base_weight", "H": "same_mixed", "I": "internal"}


def line(base, other, d):
    gain = float(base - other)
    assert d >= 0
    slope = gain + d
    if d == 0:
        assert abs(gain) < 1e-12
    optimum = float(np.clip(slope / (2 * d), 0, 1)) if d else 0.0
    best = optimum * (slope - d * optimum)
    assert best >= max(0, gain) - 1e-12
    return {
        "linear": slope,
        "quadratic": d,
        "gain": gain,
        "bestStrength": optimum,
        "upper": best,
        "noPositive": slope <= 0,
    }


def block(p, ref, e):
    mass = np.array([1 - e, e])
    pair = {k: p[score.NAMES.index(m)] for k, m in KEYS.items()}
    costs = {k: float(mass @ np.asarray(ref[m])) for k, m in KEYS.items()}
    result = {}
    for path in ("BH", "HI", "BI"):
        first, second = path
        delta = pair[second] - pair[first]
        d = float(mass @ (delta**2).mean((1, 2)))
        result[path] = line(costs[first], costs[second], d)
    assert (
        abs(result["BH"]["gain"] + result["HI"]["gain"] - result["BI"]["gain"]) < 1e-12
    )
    return result


def inputs():
    assert (
        seal.sha(score.trial.PATH) == seal.frozen.LOCK
        and seal.sha(score.tool.PATH) == score.transfer.LOCK
    )
    with (
        np.load(score.tool.PATH, allow_pickle=False) as b,
        np.load(score.trial.PATH, allow_pickle=False) as f,
        np.load(data.PATH, allow_pickle=False) as doc,
    ):
        for name in score.tool.KEYS:
            yield (
                name,
                np.concatenate([b[name], f[name]], axis=1),
                doc[name + "Matched"],
            )
    items, _, _, p, _ = seal.load()
    yield "fresh", p, np.array([item["matched"] for item in items], bool).ravel()


def report():
    path = data.root / "rtm-autoresearch-1812-break-even.json"
    assert seal.sha(path) == SOURCE and seal.sha(data.PATH) == score.trial.head.LOCK
    ref = json.loads(path.read_text())["results"]
    groups = {}
    for name, p, matched in inputs():
        for phase, start in (("usual", 0), ("shifted", 128)):
            panel = {}
            for e, values in zip(score.tool.RATES, p, strict=True):
                by_source = {}
                for flag, field in ((True, "matched"), (False, "mismatch")):
                    idx = np.flatnonzero(matched[start : start + 128] == flag) + start
                    assert len(idx) == 64
                    costs = ref[name][str(e)][field][phase]["deliveryCosts"]
                    by_source[field] = block(values[:, :, idx], costs, e)
                panel[str(e)] = by_source
            groups[name + "_" + phase] = panel
    return {
        "run": 1813,
        "source": SOURCE,
        "newTargets": 0,
        "exploratory": True,
        "definitions": KEYS,
        "panels": groups,
        "noPositiveAtTen": {
            path: sum(v["0.1"]["matched"][path]["noPositive"] for v in groups.values())
            for path in ("BH", "HI", "BI")
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
