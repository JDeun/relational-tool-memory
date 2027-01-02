"""R1663. Separate corrupted readout reconstruction from actual tool performance."""

import json
import sys

import numpy as np
import rtm_trust_reliability_consistency as test
import torch

trial, fault, seal, b = test.trial, test.fault, test.seal, test.b
score, root = seal.score, seal.root


def transport(p, r, old, y, counts):
    assert p.shape == (2, 4, 64, 64) and r.shape == (2, 64, 64)
    mid = slice(fault.START, fault.STOP)
    late = slice(fault.STOP, None)

    def comp(v, region):
        mask = np.zeros_like(y, bool)
        mask[:, region] = True
        return score.compare(v.reshape(4, 2, 8, 64), mask.reshape(4, 2, 8, 64), counts)

    clean, bad = p
    base = clean[2]
    clean_cost = comp((clean[0] - y) ** 2 - (base - y) ** 2, slice(None))
    diff = comp(r[1] - r[0], mid)
    arms = {
        "switch": (clean[0], bad[0]),
        "independent": (clean[1], bad[1]),
        "received": (base, bad[2]),
        "proxy": (clean[3], bad[3]),
        "audit": (old[0], old[2]),
        "constant": (old[1], old[3]),
    }
    harms = {m: (a - y) ** 2 - (c - y) ** 2 for m, (c, a) in arms.items()}
    modes = {}
    for name, (c, a) in arms.items():
        modes[name] = {
            "distance": comp((a - base) ** 2, mid),
            "after": comp((a - base) ** 2, late),
            "residual": comp((a - c) ** 2, late),
            "harm": comp(harms[name], mid),
            "mitigation": comp(harms["received"] - harms[name], mid),
            "vsFixed": comp(harms["constant"] - harms[name], mid),
            "cleanBrier": float(((c - y) ** 2).mean()),
            "faultBrier": float(((a - y) ** 2).mean()),
        }
    denom = modes["received"]["distance"]["gain"]
    assert denom > 0
    ratio = modes["switch"]["distance"]["gain"] / denom
    return {
        "detection": diff,
        "cleanCost": clean_cost,
        "distanceRatio": ratio,
        "cleanProbability": float(r[0, :, mid].mean()),
        "faultProbability": float(r[1, :, mid].mean()),
        "transportPass": bool(
            diff["gain"] >= 0.25 and ratio <= 0.5 and clean_cost["gain"] <= 0.00005
        ),
        "methods": modes,
    }


def evaluate(items, y, phase, p, r, old, all_preds, counts):
    valid = np.stack([e["matched"] for e in items])
    assert valid.dtype == bool and (valid.reshape(4, 2, 16).sum(-1) == 8).all()

    def take(v):
        return v[valid].reshape(4, 2, 8, 64)

    ph = take(phase)
    full = np.ones_like(ph, bool)
    stable = np.broadcast_to(np.array([False, True])[None, :, None, None], ph.shape)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(4, 32, -1)[
        ..., 0
    ]
    masks = {
        "stable": stable,
        "dynamic": ~stable,
        "novel": take(np.broadcast_to(novel[..., None], y.shape)),
    }
    masks.update({k: ph == i for i, k in enumerate(score.NAMES)})
    assert len(all_preds) == 44
    for m, pred in p.items():
        for j, mode in enumerate(test.MODES):
            if m not in seal.MODELS or mode == "proxy":
                all_preds["check_" + m + "_" + mode] = pred[0, j]
    assert len(all_preds) == 59
    losses = {k: (v - y) ** 2 for k, v in all_preds.items()}
    means = {k: float(v[valid].mean()) for k, v in losses.items()}
    best = min(means, key=means.get)
    tests = {}
    for m in seal.MODELS:
        loss = (p[m][0, 0] - y) ** 2
        vs = {k: score.compare(take(v - loss), full, counts) for k, v in losses.items()}
        d = losses["D"] - loss
        groups = {k: score.compare(take(d), mask, counts) for k, mask in masks.items()}
        wrong = float(d[~valid].mean())
        tests[m] = {
            "vs": vs,
            "groups": groups,
            "mismatch": wrong,
            "pass": bool(
                all(score.better(v) for v in vs.values())
                and wrong >= 0
                and groups["changedRule"]["bounds"][0] > 0
                and all(
                    v["n"] > 0 and v["gain"] >= 0
                    for k, v in groups.items()
                    if k != "unaffected"
                )
            ),
        }
    metrics = {
        m: transport(v[:, :, valid], r[m][:, valid], old[m][:, valid], y[valid], counts)
        for m, v in p.items()
    }
    return {"tests": tests, "direct": means, "best": best, "metrics": metrics}


def report(lock):
    assert (
        seal.sha(test.PATH) == lock
        and seal.sha(fault.PATH) == test.PARENT
        and seal.sha(trial.PATH) == fault.LOCK
    )
    items, _, key = seal.load()
    previous = json.loads(
        (root / "rtm-autoresearch-1659-reliability.json").read_bytes()
    )
    ref = json.loads((root / "rtm-autoresearch-1266-mixtures.json").read_bytes())
    base = json.loads((root / "rtm-autoresearch-1044-trial.json").read_bytes())
    assert (
        previous["source"] == fault.LOCK
        and key == previous["archive"] == base["commitment"]
        and ref["source"] == trial.PARENT
    )
    with np.load(test.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key and str(f["parent"]) == test.PARENT
        names = f["readers"].tolist()
        assert set(names) == set(seal.MODELS) | set(trial.mix.bounds.REFERENCE)
        assert tuple(f["modes"]) == test.MODES and tuple(f["scenarios"]) == (
            "clean",
            "fault",
        )
        forecasts = f["forecasts"].reshape(6, 2, 4, 8, 32, 64)
        probs = f["probability"].reshape(6, 2, 8, 32, 64)
        assert (
            0 <= probs.min() <= probs.max() <= 1 + 1e-12
            and 0 <= forecasts.min() <= forecasts.max() <= 1 + 1e-12
        )
    with np.load(fault.PATH, allow_pickle=False) as f:
        assert (
            names == f["readers"].tolist()
            and tuple(f["conditions"]) == fault.CONDITIONS
        )
        prior = f["forecasts"].reshape(6, 6, 8, 32, 64)
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert names == f["readers"].tolist() and tuple(f["modes"]) == trial.MODES
        controls = f["forecasts"].reshape(6, 5, 8, 32, 64)
    responses = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        assert seal.sha(path) == base["outcomes"][str(v)]["sha256"]
        arc = b.fresh.read(path)
        assert arc["publication"] == trial.mix.bounds.HEAD
        responses.append(trial.mix.bounds.trial.decode(v, e, arc, key))
    counts = score.draws()
    original = {
        k: np.array([e["predictions"][k] for e in items])
        for k in items[0]["predictions"]
    }
    direct = original | trial.parent()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        y, phase = map(np.stack, zip(*responses[sl], strict=True))
        a = {k: direct[k][sl] for k in ref["panels"][name]["brier"]}
        a.update(
            {
                m + "_" + mode: controls[j, i, sl]
                for j, m in enumerate(names)
                if m not in seal.MODELS
                for i, mode in enumerate(trial.MODES)
            }
        )
        p = {m: forecasts[j, :, :, sl] for j, m in enumerate(names)}
        r = {m: probs[j, :, sl] for j, m in enumerate(names)}
        old = {m: prior[j, :, sl] for j, m in enumerate(names)}
        panel = evaluate(items[sl], y, phase, p, r, old, a, counts)
        for k, v in panel["direct"].items():
            if not k.startswith("check_"):
                assert abs(v - previous["panels"][name]["brier"][k]) < 1e-12
        panels[name] = panel
    return {
        "run": 1663,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "panels": panels,
        "primary": trial.PRIMARY,
        "transportPass": all(
            p["metrics"][trial.PRIMARY]["transportPass"] for p in panels.values()
        ),
        "pass": all(p["tests"][trial.PRIMARY]["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))
