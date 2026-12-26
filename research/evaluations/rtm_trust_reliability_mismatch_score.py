"""R1665. Estimate harm from misrouting only the signal or both inputs."""

import json
import sys

import numpy as np
import rtm_trust_reliability_mismatch as trial
import torch

seal, b = trial.seal, trial.b
score, root = seal.score, seal.root


def metrics(p, w, mask, y, counts):
    early = ~np.maximum.accumulate(mask, axis=1)
    late = ~(mask | early)

    def comp(x, take=mask):
        return score.compare(x.reshape(4, 2, 8, 64), take.reshape(4, 2, 8, 64), counts)

    base = p[0, 3]
    normal = comp((p[0, 0] - y) ** 2 - (base - y) ** 2, np.ones_like(mask))
    result = {"cleanCost": normal}
    for j, condition in enumerate(trial.SCENARIOS[1:], 1):
        rows = {}
        harm = (p[j] - y) ** 2 - (p[0] - y) ** 2
        for m, a in enumerate(trial.MODES):
            distance = (p[j, m] - base) ** 2
            rows[a] = {
                "distance": comp(distance),
                "after": comp(distance, late),
                "residual": comp((p[j, m] - p[0, m]) ** 2, late),
                "harm": comp(harm[m]),
                "lateHarm": comp(harm[m], late),
                "mitigation": comp(harm[3] - harm[m]),
                "vsSign": comp((p[j, 2] - y) ** 2 - (p[j, m] - y) ** 2),
            }
        delta = comp(w[j, :, :, 2] - w[0, :, :, 2])
        den = rows["received"]["distance"]["gain"]
        assert den > 0
        ratio = rows["mixture"]["distance"]["gain"] / den
        result[condition] = {
            "methods": rows,
            "distanceRatio": ratio,
            "detection": delta,
            "pClean": float(w[0, :, :, 2][mask].mean()),
            "pMismatch": float(w[j, :, :, 2][mask].mean()),
            "pass": bool(ratio <= 0.5 and normal["gain"] <= 0.00005),
        }
    return result


def evaluate(items, y, phase, p, w, mask, direct, ref, counts):
    assert len(direct) == 59
    for m in trial.mix.bounds.REFERENCE:
        for j in range(2):
            direct[m + "_" + trial.MODES[j]] = p[m][0, j]
    assert len(direct) == 65
    return compare(items, y, phase, p, w, mask, direct, ref, counts)


def compare(items, y, phase, p, w, mask, direct, ref, counts):
    valid = np.array([e["matched"] for e in items], bool)
    assert (valid.reshape(4, 2, 16).sum(-1) == 8).all()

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
    losses = {k: (v - y) ** 2 for k, v in direct.items()}
    means = {k: float(v[valid].mean()) for k, v in losses.items()}
    for k, v in ref["direct"].items():
        assert abs(means[k] - v) < 1e-12
    tests = {}
    for m in seal.MODELS:
        loss = (p[m][0, 0] - y) ** 2
        vs = {k: score.compare(take(v - loss), full, counts) for k, v in losses.items()}
        d = losses["D"] - loss
        groups = {
            k: score.compare(take(d), window, counts) for k, window in masks.items()
        }
        wrong = float(d[~valid].mean())
        tests[m] = {
            "vs": vs,
            "groups": groups,
            "mismatch": wrong,
            "brier": float(loss[valid].mean()),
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
    results = {
        m: metrics(a[:, :, valid], w[m][:, valid], mask[valid], y[valid], counts)
        for m, a in p.items()
    }
    return {
        "tests": tests,
        "direct": means,
        "best": min(means, key=means.get),
        "metrics": results,
        "during": int(mask[valid].sum()),
    }


def inputs(lock):
    parent = trial.prior
    assert seal.sha(trial.PATH) == lock and seal.sha(parent.PATH) == trial.LOCK
    assert seal.sha(trial.trial.PATH) == parent.fault.LOCK
    items, _, key = seal.load()
    ref = json.loads((root / "rtm-autoresearch-1663-consistency.json").read_bytes())
    base = json.loads((root / "rtm-autoresearch-1044-trial.json").read_bytes())
    assert ref["source"] == trial.LOCK and key == ref["archive"] == base["commitment"]
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key and str(f["parent"]) == trial.LOCK
        names = f["readers"].tolist()
        assert (
            tuple(f["modes"]) == trial.MODES
            and tuple(f["scenarios"]) == trial.SCENARIOS
        )
        donor, raw = trial.plan()
        np.testing.assert_array_equal(f["donor"], donor)
        np.testing.assert_array_equal(f["mask"], raw)
        mask = raw.reshape(8, 32, 64)
        pred = f["forecasts"].reshape(6, 3, 5, 8, 32, 64)
        gates = f["weights"].reshape(6, 3, 8, 32, 64, 3)
        assert 0 <= pred.min() <= pred.max() <= 1 + 1e-12 and gates.min() >= 0
        np.testing.assert_allclose(gates.sum(-1), 1, atol=1e-12, rtol=0)
    direct = {
        k: np.array([e["predictions"][k] for e in items])
        for k in items[0]["predictions"]
    }
    direct.update(trial.trial.parent())
    for path, modes, prefix in (
        (trial.trial.PATH, trial.trial.MODES, ""),
        (parent.PATH, parent.MODES, "check_"),
    ):
        with np.load(path, allow_pickle=False) as f:
            assert f["readers"].tolist() == names and tuple(f["modes"]) == modes
            a = f["forecasts"][:, 0] if prefix else f["forecasts"]
            for j, m in enumerate(names):
                for i, mode in enumerate(modes):
                    direct[prefix + m + "_" + mode] = a[j, i].reshape(8, 32, 64)
    records = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        assert seal.sha(path) == base["outcomes"][str(v)]["sha256"]
        arc = b.fresh.read(path)
        assert arc["publication"] == trial.mix.bounds.HEAD
        records.append(trial.mix.bounds.trial.decode(v, e, arc, key))
    counts = score.draws()
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        y, phase = map(np.stack, zip(*records[sl], strict=True))
        ref_panel = ref["panels"][name]
        controls = {k: direct[k][sl] for k in ref_panel["direct"]}
        p = {m: pred[j, :, :, sl] for j, m in enumerate(names)}
        w = {m: gates[j, :, sl] for j, m in enumerate(names)}
        yield (
            name,
            key,
            sl,
            names,
            (items[sl], y, phase, p, w, mask[sl], controls, ref_panel, counts),
        )


def report(lock):
    panels = {}
    for name, key, _, _, args in inputs(lock):
        panels[name] = evaluate(*args)
    return {
        "run": 1665,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "panels": panels,
        "primary": trial.trial.PRIMARY,
        "pass": all(p["tests"][trial.trial.PRIMARY]["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))
