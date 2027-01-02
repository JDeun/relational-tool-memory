"""R4389-4400. Exchange both update fractions within a matched history group."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_posterior_selective_score as trial
import torch

score = trial.score
study = trial.study
train = trial.train
ROOT = study.ROOT
REGISTER = "728d93e956acab2c99abbdb6251b7645e145b5d9"
FIELDS = (
    "gain",
    "meanForecast",
    "varianceCost",
    "assignment",
    "causeAssignment",
    "withinAssignment",
    "improvedMass",
    "worsenedMass",
    "positiveGain",
    "negativeGain",
    "changedMass",
)
SOURCES = {4352: "posterior-pair", 4388: "posterior-selective"}


def effects(x, t, f, e, l, r, check=False):
    # l and r are discounts (one minus the corresponding update fraction).
    # Every row has one recipient. Columns contain possible donor histories.
    def shift(u, v):
        return u * x[:, None] + v * t[:, None] + u * v * f[:, None]

    def gain(d):
        return d * (2 * e[:, None] - d)

    d = shift(l, r)
    own = d[:, 0:1]
    g = gain(own)
    center = d.mean(1, keepdims=True)
    mean = gain(center)
    variance = ((d - center) ** 2).mean(1, keepdims=True)
    shuffled = gain(d).mean(1, keepdims=True)
    left = gain(shift(l, r[:, :1])).mean(1, keepdims=True)
    right = gain(shift(l[:, :1], r)).mean(1, keepdims=True)
    np.testing.assert_allclose(mean - variance, shuffled, atol=3e-15, rtol=0)
    out = np.concatenate(
        [
            g,
            mean,
            variance,
            g - shuffled,
            g - left,
            g - right,
            g > 0,
            g < 0,
            np.maximum(g, 0),
            np.minimum(g, 0),
            own != 0,
        ],
        axis=1,
    )
    if check:
        # Directly mix four endpoints and enumerate every donor, using plain squared loss.
        for j in range(len(l)):
            a = x[j] + t[j] + f[j]

            def value(m, n, a=a, j=j):
                pred = m * n * a + m * (1 - n) * x[j] + (1 - m) * n * t[j]
                return e[j] ** 2 - (e[j] - pred) ** 2

            m, n = l[j, 0], r[j, 0]
            full = value(m, n)
            both = np.mean([value(i, k) for i, k in zip(l[j], r[j], strict=True)])
            u = np.mean([value(i, n) for i in l[j]])
            v = np.mean([value(m, i) for i in r[j]])
            np.testing.assert_allclose(
                out[j, [0, 3, 4, 5]],
                [full, full - both, full - u, full - v],
                atol=4e-15,
                rtol=0,
            )
    return out


def fixture():
    rng = np.random.default_rng(440001)
    for size in (1, 2, 17, 32):
        a, q, ab, ba = rng.random((4, 64))
        l, r = rng.random((2, 64, size))
        for m, n in ((l, r), (l * 0, r), (l, r * 0), (l * 0, r * 0)):
            z = effects(
                ab - q,
                ba - q,
                a - ab - ba + q,
                rng.integers(2, size=64) - q,
                m,
                n,
                True,
            )
            if size == 1:
                assert not z[:, 2:6].any()
            if not m.any() and not n.any():
                assert not z.any()
            if not m.any():
                assert not z[:, 4].any() or abs(z[:, 4]).max() < 1e-15
            if not n.any():
                assert abs(z[:, 5]).max() < 1e-15


def rates(run, source):
    arm = train.prior if run == 4352 else train
    values = []
    for seed, lock in zip(train.dual.train.SEEDS, source["weights"], strict=True):
        path = arm.output(seed)
        assert study.sha(path) == lock
        with np.load(path) as z:
            assert int(z["seed"]) == seed
            values.append(z["scores"][:2])
    z = np.stack(values)
    u = 1 + np.tanh(z[..., 0].clip(max=0))
    if run == 4352:
        u = 1 / (1 + 0.25 * np.exp(-2 * z[..., 0]))
    return np.stack([1 - u, -np.tanh(z[..., 1].clip(max=0))], -1)


def panel_effects(panel, i, t, features, discount):
    n, p, q, w, y, v, *_ = panel
    run, lock = score.factor.alignment.SOURCES[i]
    path = ROOT / f"rtm-autoresearch-{run}-pool-inputs.npz"
    assert study.sha(path) == lock
    with np.load(path) as z:
        start = z["steps"][:, 5] + 2
        np.testing.assert_array_equal(v, z["steps"][:, 6])
    valid = v > start
    np.testing.assert_array_equal(features[f"{n}_refresh_use"], valid)
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    ab, ba = score.study.cross_predictions(i)[:, t]
    a = p[t]
    b = q[t]
    h, j, k = np.where(((a != b) | (a != ab) | (a != ba)) & (w[t, ..., None] > 0))
    assert (k >= start[h]).all()
    key = 2 * (h // 32) + valid[h]
    late = valid[h] & (k >= v[h])
    target = y[h, k]
    output = np.zeros((2, 256, 64, len(FIELDS)))
    for group in np.unique(key):
        # Rotate each donor list so the recipient's own signal is always first.
        donors = np.flatnonzero(2 * (np.arange(256) // 32) + valid == group)
        row = np.flatnonzero(key == group)
        for sel in np.array_split(row, 1 + len(row) // 2048):
            m = h[sel]
            ids = (np.searchsorted(donors, m)[:, None] + np.arange(len(donors))) % len(
                donors
            )
            donor = donors[ids]
            np.testing.assert_array_equal(donor[:, 0], m)
            path = j[sel, None]
            index = np.where(late[sel, None], last[donor, path], first[donor, path])
            ix = m, j[sel], k[sel]
            x = ab[ix] - b[ix]
            t0 = ba[ix] - b[ix]
            f = (a[ix] - ba[ix]) - x
            e = target[sel] - b[ix]
            for method in (0, 1):
                agg = np.zeros((len(m), len(FIELDS)))
                for z in discount[:, method]:
                    l, r = np.moveaxis(z[index], -1, 0)
                    agg += effects(x, t0, f, e, l, r)
                np.add.at(
                    output[method],
                    (m, k[sel]),
                    agg * w[t, m, j[sel], None] / len(discount),
                )
    return output


def analyze(run, features, panels, meta):
    path = ROOT / f"rtm-autoresearch-{run}-{SOURCES[run]}.json"
    source = json.loads(path.read_text())
    assert source["run"] == run and source["methods"][:2] == ["internal", "direct"]
    off = source["methods"].index("global" if run == 4352 else "relationOff")
    discount = rates(run, source)
    audit = []
    rows = {}
    for i, panel in enumerate(panels):
        n = panel[0]
        assert n == meta[i][0]
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            result = panel_effects(panel, i, t, features, discount)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                for part, mask in meta[i][2].items():
                    key = f"{n}/{env}/{s}/{part}"
                    z = result[:, sl][:, mask[sl]].mean(1)
                    true = source["rows"][key]
                    for expected in (
                        np.array(true[:2]) - true[off],
                        z[:, 1] - z[:, 2] + z[:, 3],
                        z[:, 8] + z[:, 9],
                    ):
                        audit.append(float(abs(z[:, 0] - expected).max()))
                    assert np.all(z[:, 6] + z[:, 7] <= z[:, 10] + 1e-14)
                    rows[key] = z.tolist()
    assert max(audit) < 2e-15 and len(rows) == 72
    diagnostics = {}
    for part in ("all", "returnedFault"):
        metrics = []
        for n in score.factor.RUNS:
            x = np.array(
                [
                    v
                    for k, v in rows.items()
                    if k.startswith(f"{n}/") and k.endswith("/" + part)
                ]
            )
            assert x.shape == (4, 2, len(FIELDS))
            metrics.append(np.stack([x[:, 0, 3], x[:, 0, 3] - x[:, 1, 3]], axis=1))
        data = np.stack(metrics)
        wins = (data > 0).sum((0, 1))
        avg = data.mean(1)
        diagnostics[part] = {
            "wins": wins.tolist(),
            "trialMeans": avg.tolist(),
            "supported": bool((wins >= 8).all() and (avg > 0).all()),
        }
    return {
        "source": study.sha(path),
        "rows": rows,
        "maxError": max(audit),
        "diagnostics": diagnostics,
        "support": all(v["supported"] for v in diagnostics.values()),
    }


def report(check):
    fixture()
    if check:
        print("exhaustive donor fixtures passed")
        return
    features = train.prior.base.prior.prepare()[2]
    panels = list(score.prior.panels())
    meta = list(score.study.old.metadata())
    arms = {run: analyze(run, features, panels, meta) for run in SOURCES}
    print(
        json.dumps(
            {
                "run": 4400,
                "registration": REGISTER,
                "fields": FIELDS,
                "methods": ["internal", "direct"],
                "arms": arms,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    report(parser.parse_args().check)
