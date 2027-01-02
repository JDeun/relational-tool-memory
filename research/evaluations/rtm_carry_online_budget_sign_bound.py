"""R4021-4032. Label-aware upper limits for ignoring or rescaling an existing correction."""

import json

import numpy as np
import rtm_carry_online_budget_confirm_sign as prior
import torch

score = prior.score
ROOT = prior.ROOT
sha = prior.sha
SOURCE = ROOT / "rtm-autoresearch-4020-confirm-sign.json"
NAMES = (
    "confirmedOnly",
    "lateOnly",
    "anyTime",
    "sameSign",
    "unrestricted",
    "lateUnrestricted",
    "original",
    "confirmed",
    "off",
)


def bound(panel, i, t, features, signals, table):
    n, p, q, w, y, v, *_ = panel
    num, lock = score.factor.alignment.SOURCES[i]
    source = ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert sha(source) == lock and np.isin(y, [0, 1]).all()
    with np.load(source) as f:
        u = f["steps"][:, 5] + 2
    valid = v > u
    np.testing.assert_array_equal(features[f"{n}_refresh_use"], valid)
    all_scores = prior.swap.signals(features, n, t, signals)[:, :2]
    ab = score.study.cross_predictions(i)[0, t]
    change = ab + 0.8 * (q[t] - ab) - p[t]
    h, r, k = np.where((change != 0) & (w[t, :, :, None] > 0))
    d = change[h, r, k]
    a = p[t, h, r, k]
    target = y[h, k]
    assert (
        min(a.min(), (a + d).min()) >= -1e-14
        and max(a.max(), (a + d).max()) <= 1 + 1e-14
    )
    late = valid[h] & (k >= v[h])
    age = k - np.where(late, v[h], u[h])
    assert age.min() >= 0
    b = table[2 * (age + 64 * late) + (d > 0)]
    assert b.min() >= 0 and b.max() <= 1
    direction = (d < 0).astype(int)
    z = all_scores[:, :, late.astype(int), h, r, direction]
    same = late & (z * all_scores[:, :, 0, h, r, direction] > 0)
    rate = b * (1 - abs(z)) + np.maximum(0, z)
    endpoint = np.where(z == 0, b, (z > 0).astype(float))

    def gain(ratio):
        return (a - target) ** 2 - (a + d * ratio - target) ** 2

    def choose(left, right):
        pick = np.where((2 * target - 1) * d * (right - left) > 0, right, left)
        actual = gain(pick)
        np.testing.assert_allclose(
            actual, np.maximum(gain(left), gain(right)), rtol=0, atol=1e-15
        )
        return actual

    off = gain(b)
    free = choose(0.0, 1.0)
    best = choose(b, rate)
    up = choose(b, endpoint)
    raw = gain(rate)
    confirmed = np.where(same, raw, off)
    limited = np.where(same, best, off)
    delay = np.where(late, best, off)
    latefree = np.where(late, free, off)
    cells = np.stack(
        np.broadcast_arrays(
            limited, delay, best, up, free, latefree, raw, confirmed, off
        )
    )
    for bigger, smaller in (
        (0, 7),
        (0, 8),
        (1, 0),
        (2, 1),
        (2, 6),
        (3, 2),
        (4, 3),
        (5, 1),
        (4, 5),
    ):
        assert (cells[bigger] - cells[smaller]).min() > -2e-15
    values = np.zeros((9, 2, 256, 64))
    np.add.at(values, (slice(None), slice(None), h, k), cells.mean(1) * w[t, h, r])
    eligible = np.zeros_like(y, dtype=bool)
    eligible[h[late], k[late]] = True
    return values, eligible


def report():
    ref = json.loads(SOURCE.read_text())
    assert ref["sources"] == [prior.port.LOCK, sha(prior.SECOND)]
    assert (
        sha(prior.port.SOURCE) == prior.port.LOCK
        and sha(prior.old.TABLE) == prior.old.TABLE_LOCK
    )
    external = json.loads(prior.old.TABLE.read_text())
    table = np.array(external["development"]["direction"]["beta"])
    with np.load(prior.both.dual.train.PATH) as f:
        features = {k: f[k] for k in f.files if k.endswith(("_index", "_use"))}
    result = {}
    errors = []
    for model, path in (
        (prior.both.prior, prior.port.SOURCE),
        (prior.both, prior.SECOND),
    ):
        saved = json.loads(path.read_text())
        tag = str(saved["run"])
        sig = prior.signals(model, saved)
        rows = {}
        counts = {}
        for i, (panel, meta) in enumerate(
            zip(score.prior.panels(), score.study.old.metadata(), strict=True)
        ):
            n = panel[0]
            assert n == meta[0] == score.factor.RUNS[i]
            for t, schedule in enumerate(score.factor.seal.SCHEDULES):
                effects, eligible = bound(panel, i, t, features, sig, table)
                for j, env in enumerate(("usual", "shifted")):
                    for name, flag in meta[2].items():
                        key = f"{n}/{env}/{schedule}/{name}"
                        mask = flag & (np.arange(256)[:, None] // 128 == j)
                        counts[key] = [int((eligible & mask).sum()), int(mask.sum())]
                        row = effects[:, :, mask].mean(-1)
                        expected = np.array(ref["families"][tag]["rows"][key])
                        errors.append(
                            abs(row[6:] - expected[[[1, 6], [0, 5], [4, 4]]]).max()
                        )
                        rows[key] = row
        assert len(rows) == 72
        trials = np.stack(
            [
                np.mean(
                    [
                        v
                        for k, v in rows.items()
                        if k.startswith(f"{n}/") and k.endswith("/all")
                    ],
                    0,
                )
                for n in score.factor.RUNS
            ]
        )
        protected = np.stack(
            [rows[f"3456/shifted/{s}/change"] for s in score.factor.seal.SCHEDULES]
        )
        targets = np.array(external["developmentTargets"])
        assert targets.shape == (5,) and not targets[3:].any()
        ok = np.concatenate([trials, protected], axis=0) * 1e6 >= targets[:, None, None]
        result[tag] = {
            "rows": {k: v.tolist() for k, v in rows.items()},
            "lateEligible": counts,
            "trials": trials.tolist(),
            "protected": protected.tolist(),
            "meets": ok.tolist(),
            "possible": ok.all(0).tolist(),
        }
    assert max(errors) < 2e-15
    doc = {
        "run": 4032,
        "registration": "2f3f1a05",
        "source": sha(SOURCE),
        "methods": ["internal", "direct"],
        "names": NAMES,
        "oracle": True,
        "targets": external["developmentTargets"],
        "families": result,
        "maxError": float(max(errors)),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
