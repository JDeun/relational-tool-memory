"""R3520–3524. Compare matched fresh writes with fixed inputs on three trials."""

import json

import numpy as np
import rtm_carry_online_budget_rewrite as experiment
import torch

old = experiment.alignment.old
names = experiment.frozen.METHODS[:6]


def rates(z, groups, n, arm):
    pair = []
    for stage in experiment.STAGES:
        key = f"{n}_{stage}"
        _, ref, use = groups[key]
        np.testing.assert_array_equal(z[key + "_use"], use)
        raw = z[key + "_" + arm]
        assert raw.shape == ref.shape and np.isfinite(raw).all()
        ratio = 1 / (1 + 0.25 * np.exp(-2 * raw))
        if arm == "fixed":
            np.testing.assert_allclose(
                ratio, 1 / (1 + 0.25 * np.exp(-2 * ref)), atol=1e-9, rtol=0
            )
        current = ratio.reshape(5, 6, 2, -1, 9)
        if stage == "initial":
            assert use.all()
            pair.append(current)
        else:
            last = pair[0].copy()
            last[:, :, :, use] = current
            pair.append(last)
    assert all((x[:, 5] == 0.8).all() for x in pair)
    return pair


def evaluate(panel, mask, first, last):
    n, p, q, w, y, when, *_ = panel
    rows = {}
    omitted = []
    late = np.arange(64) >= when[:, None, None]
    for t, s in enumerate(old.seal.SCHEDULES):
        a, b = first[:, :, t], last[:, :, t]
        delta = q[t] - p[t]
        before = p[t] - y[:, None]
        benefit = []
        for x, z in zip(a, b, strict=True):
            ratio = np.where(late, z[..., None], x[..., None])
            benefit.append(before**2 - (before + ratio * delta) ** 2)
        gain = np.mean(benefit, 0)
        expected = np.zeros_like(gain)
        for flag, x in ((~late, a), (late, b)):
            expected -= flag * (
                2 * before * delta * x.mean(0)[..., None]
                + delta**2 * (x**2).mean(0)[..., None]
            )
        np.testing.assert_allclose(gain, expected, atol=1e-15, rtol=0)
        score = (w[t, :, :, None] * gain).sum(2)
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * (j + 1))
            for name, keep in mask.items():
                rows[f"{env}/{s}/{name}"] = score[:, sl][:, keep[sl]].mean(1)
        if n == 3456:
            with np.load(old.prior.reader.PATH) as f:
                weight = old.reweight(f["grid"][t, ..., 5, 0], w[t])
            omitted.append((weight[..., None] * gain).sum(2).mean((1, 2)))
    return rows, np.mean(omitted, 0).tolist() if omitted else None


def report():
    groups = experiment.build()
    with np.load(experiment.PATH) as f:
        z = dict(f)
    assert (
        z["ordinary"].tolist() == [6, 0]
        and tuple(z["seeds"]) == experiment.frozen.SEEDS
    )
    assert tuple(z["weights"]) == tuple(
        experiment.model.sha(p) for p in experiment.frozen.weights()
    )
    errors = []
    trials = {}
    wins = 0
    passed = True
    for panel, meta in zip(old.prior.panels(), old.metadata(), strict=True):
        n = panel[0]
        assert n == meta[0]
        record = {}
        for arm in experiment.ARMS:
            first, last = rates(z, groups, n, arm)
            if arm == "fixed":
                for a, b in zip((first, last), panel[6:8], strict=True):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
            rows, omitted = evaluate(panel, meta[2], first, last)
            if arm == "fixed":
                for k, v in rows.items():
                    errors.extend(abs(v - [panel[-1][k][m] for m in names]))
            full = np.stack([v for k, v in rows.items() if k.endswith("/all")])
            guard = np.stack([v for k, v in rows.items() if not k.endswith("/all")])
            assert full.shape == (4, 6) and guard.shape == (20, 6)
            record[arm] = {
                "rows": {k: v.tolist() for k, v in rows.items()},
                "mean": full.mean(0).tolist(),
                "losses": (guard < 0).sum(0).tolist(),
                "omitted": omitted,
            }
        a, b = record["fixed"], record["updated"]
        improve = sum(
            v[0] > a["rows"][k][0] for k, v in b["rows"].items() if k.endswith("/all")
        )
        wins += improve
        passed = (
            passed
            and b["mean"][0] > max(a["mean"][0], *[b["mean"][j] for j in (1, 3, 4, 5)])
            and b["losses"][0] <= a["losses"][0]
        )
        if n == 3456:
            passed = passed and b["omitted"][0] > a["omitted"][0]
        trials[n] = {**record, "wins": improve}
    assert len(errors) == 432 and max(errors) < 1e-15
    return {
        "run": 3524,
        "source": experiment.model.sha(experiment.PATH),
        "methods": names,
        "wins": wins,
        "pass": passed and wins >= 8,
        "maxError": float(max(errors)),
        "trials": trials,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
