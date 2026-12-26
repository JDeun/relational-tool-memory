"""R1044–51. Paired timing-transfer tests. Called only after the signed trial."""

import numpy as np
import rtm_age_panel as panel

NAMES = (
    "unaffected",
    "changedRule",
    "inspectionFault",
    "returnedRule",
    "returnedInspection",
)
BASE = "age_legacy"
DIRECT = "age_both"


def draws():
    rng = np.random.default_rng(104401)
    idx = rng.integers(8, size=(50000, 4, 2, 8))
    offsets = 8 * np.arange(8).reshape(4, 2, 1)
    matrix = np.zeros((len(idx), 64), dtype=np.float64)
    np.add.at(
        matrix, (np.arange(len(idx))[:, None], (idx + offsets).reshape(-1, 64)), 1
    )
    assert (matrix.reshape(-1, 4, 2, 8).sum(3) == 8).all()
    return matrix


def compare(delta, mask, counts):
    assert delta.shape == mask.shape == (4, 2, 8, 64) and mask.dtype == bool
    n = mask.sum(-1).reshape(-1)
    differences = (delta * mask).sum(-1).reshape(-1)
    den = counts @ n
    samples = np.divide(
        counts @ differences, den, out=np.full(len(den), -1.0), where=den > 0
    )
    per = n.reshape(4, -1).sum(1)
    return {
        "n": int(n.sum()),
        "empty": int((den == 0).sum()),
        "gain": float(differences.sum() / max(1, n.sum())) if n.sum() else -1.0,
        "bounds": np.quantile(samples, [0.025, 0.975]).tolist(),
        "families": (differences.reshape(4, -1).sum(1) / np.maximum(per, 1)).tolist(),
    }


def better(stat):
    return (
        stat["gain"] >= 0.0005 and stat["bounds"][0] > 0 and min(stat["families"]) > 0
    )


def evaluate(items, y, phase, extra, counts):
    assert len(items) == 4 and y.shape == phase.shape == (4, 32, 64)
    assert np.isin(y, [0, 1]).all() and np.isin(phase, range(5)).all()
    valid = np.array([e["matched"] for e in items], bool)
    assert (valid.reshape(4, 2, 16).sum(2) == 8).all()

    def take(x):
        return np.asarray(x)[valid].reshape(4, 2, 8, -1)

    changes = take(phase)
    assert (changes[:, 1] == 0).all() and ((changes[:, 0] > 0).any(-1)).all()
    novel = take([e["data"]["novel"] for e in items])[..., 0].astype(bool)
    assert novel.any() and not novel.all()
    predictions = {
        k: np.array([e["predictions"][k] for e in items])
        for k in items[0]["predictions"]
    }
    assert len(predictions) == 17 and not predictions.keys() & extra.keys()
    force = np.array([e["force"] for e in items])
    arms = predictions | extra | {"force": force}
    assert all(
        x.shape == y.shape and x.min() >= 0 and x.max() <= 1 for x in arms.values()
    )
    np.testing.assert_array_equal(
        predictions[DIRECT][~valid], predictions["ignore"][~valid]
    )
    np.testing.assert_array_equal(predictions[DIRECT][valid], force[valid])
    losses = {k: (x - y) ** 2 for k, x in arms.items()}
    wrong = {k: float(x[~valid].mean()) for k, x in losses.items()}
    good = {k: take(x) for k, x in losses.items()}
    full = np.ones_like(changes, bool)

    def test(name):
        vs = {
            k: compare(good[k] - good[name], full, counts)
            for k in predictions
            if k != name
        }
        d = good[BASE] - good[name]
        phases = {k: compare(d, changes == i, counts) for i, k in enumerate(NAMES)}
        env = d.mean((0, 2, 3)).tolist()
        ref = DIRECT if name != DIRECT else BASE
        unseen = float((good[ref] - good[name])[novel].mean())
        mismatched = wrong[ref] - wrong[name]
        ok = (
            all(better(s) for s in vs.values())
            and min(env) >= 0
            and phases["changedRule"]["bounds"][0] > 0
            and all(phases[k]["gain"] >= 0 for k in NAMES[2:])
            and unseen >= 0
            and (name == DIRECT or mismatched >= 0)
        )
        return {
            "vs": vs,
            "phases": phases,
            "environmentVsLegacy": env,
            "transferReference": ref,
            "novelGain": unseen,
            "wrongGain": mismatched,
            "pass": bool(ok),
        }

    tests = {k: test(k) for k in (DIRECT, *extra)}
    primary = tests[DIRECT]
    alarm = panel.evidence.alarm(take([e["alarm"] for e in items]), changes)
    assert alarm["stable"] == alarm["dynamic"] == 32
    return {
        "matched": int(full.sum()),
        "novel": int(novel.sum() * 64),
        "brier": {k: float(x.mean()) for k, x in good.items()},
        "mismatchedBrier": wrong,
        "excludeVsForce": wrong["force"] - wrong["ignore"],
        "alarm": alarm,
        "detectionPass": alarm["stableAlerts"] <= 3 and alarm["detected"] >= 16,
        "directReplication": better(primary["vs"][BASE])
        and min(primary["environmentVsLegacy"]) >= 0
        and primary["novelGain"] >= 0,
        "tests": tests,
    }
