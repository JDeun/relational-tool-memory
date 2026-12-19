"""R3297–3304. Decompose held-out trust by mean, stratum and individual response."""

import json

import numpy as np
import rtm_carry_online_budget_trust_score as score

fit = score.fit
data = score.data
PREVIOUS = data.root / "rtm-autoresearch-3296-trust-score.json"
METHODS = score.METHODS[:5]
CONTROLS = ("actual", "mean", "stratified", "resampled")


def controls(rates, w, group):
    assert rates.shape == (5, 128, 9) and w.shape == group.shape == (128, 9)
    avg = (rates * w).sum((1, 2), keepdims=True) / w.sum()
    simple = np.broadcast_to(avg, rates.shape)
    matched = np.empty_like(rates)
    second = np.empty_like(rates)
    assert np.array_equal(np.unique(group), np.arange(4))
    for i in range(4):
        flag = group == i
        assert w[flag].sum() > 0
        dist = w[flag] / w[flag].sum()
        values = rates[:, flag]
        matched[:, flag] = (values @ dist)[:, None]
        second[:, flag] = (values**2 @ dist)[:, None]
    # A randomized reassignment preserves the second moment as well.
    first = np.stack([rates, simple, matched, matched], axis=1)
    square = first**2
    square[:, 3] = second
    np.testing.assert_allclose(
        (first * w).sum((2, 3)),
        np.repeat((rates * w).sum((1, 2))[:, None], 4, 1),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        (square[:, 3] * w).sum((1, 2)), (rates**2 * w).sum((1, 2)), rtol=0, atol=1e-12
    )
    return first, square


def block(rates, w, p, q, y, corrected, arrival, next_step):
    group = 2 * corrected + (arrival >= next_step)[:, None]
    first, square = controls(rates, w, group)
    delta = q - p
    b = 2 * (y[:, None] - p) * delta
    a = delta**2
    g = np.einsum("mkij,ijt->mkit", first * w, b) - np.einsum(
        "mkij,ijt->mkit", square * w, a
    )
    np.testing.assert_allclose(
        g[:, 2] - g[:, 3],
        np.einsum("mij,ijt->mit", (square[:, 3] - square[:, 2]) * w, a),
        atol=1e-15,
        rtol=0,
    )
    assert (g[:, 2] >= g[:, 3] - 1e-15).all()
    # Verify the resampling integral via explicit weighted draws, one
    # nonzero-weight target per group, summing over all possible donors.
    for k in range(4):
        match = group == k
        h, j = np.argwhere(match & (w > 0))[0]
        draws = rates[:, match, None]
        mix = p[h, j] + draws * delta[h, j]
        explicit = (p[h, j] - y[h]) ** 2 - (mix - y[h]) ** 2
        gain = np.einsum("mlt,l->mt", explicit, w[match] / w[match].sum())
        calc = first[:, 3, h, j, None] * b[h, j] - square[:, 3, h, j, None] * a[h, j]
        np.testing.assert_allclose(gain, calc, atol=1e-14, rtol=0)
    ref = np.einsum("ij,ijt->it", w, b - a)
    late = np.arange(64) >= next_step[:, None]
    parts = np.stack(
        [((g[:, 0] - ref) * mask).mean((1, 2)) for mask in (~late, late)], axis=-1
    )
    np.testing.assert_allclose(
        parts.sum(1), g[:, 0].mean((1, 2)) - ref.mean(), atol=1e-15, rtol=0
    )
    return g, parts


def report():
    assert (
        data.sha(PREVIOUS)
        == "4f023e1a62959b7a71d4c2e6a5659a6a923eab1ac6b78d2de91243eaaab80d35"
    )
    doc = json.loads(PREVIOUS.read_text())
    assert doc["weights"] == data.sha(fit.PATH)
    x, rows = fit.inputs()
    rates = score.read(fit.PATH, rows)[0][:5]
    table = {}
    parts = {}
    for r, n in enumerate(data.RUNS[5:]):
        i = r + 5
        for t, s in enumerate(data.primary.SCHEDULES):
            for j, e in enumerate(data.primary.gate.prior.ENVS):
                sl = slice(128 * j, 128 * (j + 1))
                tag = f"{n}/{e}/{s}"
                g, v = block(
                    rates[:, r, t, sl],
                    x["weight"][i, t, 0, sl],
                    x["first"][i, t, sl],
                    x["second"][i, t, sl],
                    *[
                        x[k][i, sl]
                        for k in ("targets", "corrected", "arrival", "nextStep")
                    ],
                )
                parts[tag] = v
                for phase, m in zip(data.PHASES, x["masks"][i], strict=True):
                    key = f"{tag}/{phase}"
                    table[key] = g[:, :, m[sl]].mean(-1)
                    expected = doc["rows"][key]
                    np.testing.assert_allclose(
                        table[key][:, 0], expected[:5], rtol=0, atol=1e-15
                    )
                    if phase == "all":
                        np.testing.assert_allclose(
                            table[key][:, 0] - expected[-2],
                            v.sum(1),
                            rtol=0,
                            atol=1e-15,
                        )
    overall = np.stack([v for k, v in table.items() if k.endswith("/all")])
    safe = np.stack([v for k, v in table.items() if not k.endswith("/all")])
    assert overall.shape == (8, 5, 4) and safe.shape == (40, 5, 4)
    result = {}
    for m, name in enumerate(METHODS):
        items = overall[:, m]
        wins = (items[:, 0, None] > items[:, 1:]).sum(0)
        mean = items.mean(0)
        losses = (safe[:, m] < 0).sum(0)
        passed = (
            (wins >= 5).all()
            and (mean[0] > mean[1:]).all()
            and (losses[0] <= losses[1:]).all()
        )
        result[name] = {
            "pass": bool(passed),
            "mean": mean.tolist(),
            "wins": wins.tolist(),
            "losses": losses.tolist(),
            "split": np.mean(list(parts.values()), axis=0)[m].tolist(),
            "parts": {k: v[m].tolist() for k, v in parts.items()},
            "rows": {k: v[m].tolist() for k, v in table.items()},
        }
    return {
        "run": 3304,
        "source": data.sha(PREVIOUS),
        "controls": CONTROLS,
        "models": result,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
