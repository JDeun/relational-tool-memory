"""R4686–4700. Choose the extra read only when recovery is the modal cause."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_verified_blend as blend
import torch

src = blend.source
prior = src.previous
REF = blend.ROOT / "rtm-autoresearch-4676-verified-blend.json"
LOCK = "308f528cfcc2f65210f5c749398e1c9e75377dda596fc3c9ad3897e8bf7f7888"
REGISTER = "57b676044a70d181a59d23b720417470ad2ccea6"
METHODS = (*blend.METHODS[:9], "always", "first", "fixed")
SEEDS = tuple(range(470001, 470007))


def choose(x):
    change, fault, returned = x[:, 4:7].T
    normal = 1 - change - fault - returned
    assert normal.min() > -1e-12 and x[:, 4:7].min() >= 0
    return returned > np.maximum(np.maximum(change, fault), normal) + 1e-12


def check():
    x = np.zeros((6, 16))
    x[:, 4:7] = [
        [0, 0, 0],
        [0.25, 0.25, 0.25],
        [0.2, 0.21, 0.3],
        [0.4, 0.1, 0.4],
        [0, 0, 0.5 + 1e-13],
        [0.1, 0.2, 0.6],
    ]
    np.testing.assert_array_equal(choose(x), [0, 0, 1, 0, 0, 1])
    x[:, 4:7] = [0, 0.9, 0.1]
    assert not choose(x).any()
    x[:, 4:7] = [0, 0, 1]
    assert choose(x).all()


def policy(table, cap, features, signals, gate, n, t, p, q, steps, ab, ba):
    u = steps[:, 5] + 2
    v = steps[:, 6]
    loc = src.index(features, n, t, u, v)
    opened = gate[loc]
    move, early, key = prior.fit.cells(p, q, ab, ba, u, v)
    time = np.arange(64)
    late = (v > u)[:, None, None] & (time >= v[:, None, None])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    m = np.minimum(
        table[2 * (age + 64 * late) + (move > 0)], np.where(early, cap[key], 1.0)
    )
    active = opened & (time >= u[:, None, None])
    change = np.zeros_like(active)
    for raw in signals:
        z = raw[0, loc, (move < 0).astype(int)]
        delta = move * z * np.where(z < 0, m, 1 - m) / 4
        change |= active & (abs(delta) > 1e-12)
    return active, change


def report():
    assert src.sha(REF) == LOCK
    ref = json.loads(REF.read_text())
    assert src.sha(blend.REPORT) == ref["source"]
    _, (_, table, _, cap, features, scores), hashes, files = src.inputs(False)
    previous = json.loads(blend.REPORT.read_text())
    assert previous["inputs"] == hashes and previous["weights"] == files
    signals = scores[:, :7]
    terms = blend.coefficients(signals)
    gate = choose(features["x"])
    assert gate.any() and not gate.all()
    masks = list(prior.score.study.old.metadata())
    activity = {}

    def gains(panel, i, t):
        n, p, q, w, _y, v, *_ = panel
        with np.load(blend.train.state.path(i + 5)) as data:
            steps, flips = data["steps"], data["flips"]
            masses = data["state"][1, t]
        ab, ba = prior.score.study.cross_predictions(i)[:, t]
        active, changed = policy(
            table, cap, features, signals, gate, n, t, p[t], q[t], steps, ab, ba
        )
        u = steps[:, 5] + 2
        use = v > u
        raw = features["x"]
        shares = {}
        for j, name in enumerate(("initial", "refresh")):
            keep = np.ones(256, bool) if not j else use
            ix = features[f"{n}_{name}_index"].reshape(2, -1, 9)[t]
            np.testing.assert_array_equal(raw[ix, 4:7], masses[keep, j])
            s = (u if not j else v)[keep]
            read = np.take_along_axis(active[keep], s[:, None, None], axis=-1)[..., 0]
            np.testing.assert_array_equal(read, gate[ix])
            mass = w[t, keep]
            shares[name] = [float(mass[read].sum()), float(mass.sum())]
        count, err = prior.fit.route.prior.trace.prefix.audit(
            active.astype(float), steps, flips
        )
        assert count > 0 and err == 0
        # The gate was fixed using only the stored prefix. Loss and reporting follow.
        g, checks = blend.gains(panel, i, t, table, cap, features, signals, terms)
        result = g.copy()
        result[:7] = np.where(active, g[:7], g[1])
        result[9] = g[0]
        assert not np.where(active, 0, result[0] - result[1]).any()
        assert not np.where(active, result[0] - result[9], 0).any()
        valid = (changed & (w[t, ..., None] > 0)).any(1)
        assert n == masks[i][0]
        for part in ("all", "matchedReturn"):
            take = masks[i][2][part]
            shares[part] = [int((valid & take).sum()), int(take.sum())]
        activity[f"{n}/{prior.score.factor.seal.SCHEDULES[t]}"] = shares
        return result, checks

    def validate(k, row):
        baseline = np.asarray(ref["rows"][k])
        return float(
            abs(row[[1, 7, 8, 9, 10, 11]] - baseline[[1, 7, 8, 0, 10, 11]]).max()
        )

    result = prior.paired.evaluate(METHODS, SEEDS, gains, validate)
    assert len(result["tests"]) == 132
    return {
        "run": 4700,
        "registration": REGISTER,
        "source": LOCK,
        "active": activity,
        "eligibleRows": int(gate.sum()),
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check()
    if not p.parse_args().check:
        print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
