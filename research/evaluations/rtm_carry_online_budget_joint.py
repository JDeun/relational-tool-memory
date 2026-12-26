"""R3393–3400. Jointly resample histories across three frozen trust experiments."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_downside as downside
import rtm_carry_online_current_trust_sensitivity as simultaneous

cause = downside.base
score = cause.score
data = score.data
primary = data.primary
CONTROLS = ("hold", "relationOff", "direct", "mlp", "linearized", "full")
METHODS = ("internal", *CONTROLS)
SEEDS = (340001, 340002, 340003, 340004)
SOURCE = data.root / "rtm-autoresearch-3392-downside-score.json"
LOCK = "000817a20d3366b3a3f0915b81b5fc3225b5d43b8a5087c1aef4bc9f5cdc5036"


def policies():
    d, docs = cause.validate()
    original, rows = score.fit.inputs()
    tests = score.train.stages(original, rows)
    for key, ref in (("3324", cause.REF), ("3372", downside.REF), ("3392", SOURCE)):
        stats = json.loads(ref.read_text())
        assert tuple(stats["methods"]) == score.METHODS
        pairs = []
        for seed in downside.SEEDS:
            if key == "3324":
                weight = score.train.output(seed)
                first, last, _ = score.read(seed, tests)
            elif key == "3372":
                weight = cause.study.output(seed)
                first, last, _ = cause.read(seed, docs)
            else:
                weight = downside.output(seed)
                with patch.object(cause.study, "output", downside.output):
                    first, last, _ = cause.read(seed, docs)
            assert data.sha(weight) == stats["repeats"][str(seed)]["weights"]
            pairs.append((first, last))
        yield key, stats["average"]["rows"], d, pairs


def values(d, pairs, r, t):
    i = r + 5
    late = np.arange(64) >= d["nextStep"][i, :, None, None]
    p = d["first"][i, t]
    delta = d["second"][i, t] - p
    y = d["targets"][i, :, None]
    # Sum over request times first. Both moments, not only the first,
    # must be averaged across the five training orders.
    b = 2 * (y - p) * delta
    a = delta**2
    moments = [((b * mask).mean(-1), (a * mask).mean(-1)) for mask in (~late, late)]
    result = []
    for initial, refresh in pairs:
        first = initial[:, r, t]
        last = refresh[:, r, t]
        gain = np.zeros((len(METHODS), 256, 9))
        for rates, (linear, quad) in zip((first, last), moments, strict=True):
            u = np.stack(
                [
                    rates[0],
                    first[0],
                    rates[5],
                    rates[1],
                    rates[3],
                    rates[4],
                    np.ones_like(first[0]),
                ]
            )
            gain += u * linear - u**2 * quad
        result.append(gain)
    return np.mean(result, axis=0)


def group(error, gain, weights):
    # Symmetric pair benefit with exactly one additional review and equal tie odds.
    w = data.a.W
    d = error[:, None, :, None] - error[None, :, None, :]
    prob = (np.sign(d) + 1) * 0.5
    prob[np.arange(32), np.arange(32)] = 0
    marginal = (prob @ w) * w
    np.testing.assert_allclose(marginal.sum(1) / 31, weights, atol=1e-15, rtol=0)
    sides = np.einsum("ijp,mip->mij", marginal, gain)
    table = (sides + sides.transpose(0, 2, 1)) / 2
    incident = table.sum(2) / 31
    theta = incident.mean(1)
    pseudo = data.a.pseudo(incident)
    for i in range(32):
        removed = np.delete(np.delete(table, i, axis=1), i, axis=2)
        explicit = 32 * theta - 31 * removed.sum((1, 2)) / (31 * 30)
        np.testing.assert_allclose(pseudo[:, i], explicit, atol=1e-15, rtol=0)
    return pseudo


def report():
    assert data.sha(SOURCE) == LOCK
    assert (
        data.sha(cause.REF)
        == "96db2c3fa0fa041409f79cb4cf353aa0967f52998af46193b6f78014abec170a"
    )
    assert (
        data.sha(downside.REF)
        == "f4c9ae0682b3a3fbf6681d6a23cccb8eaaac864cc19582693774e1d43c428e6c"
    )
    e = score.fit.request.inputs()[-2:, ..., 0]
    panel = list(policies())
    estimates = []
    labels = []
    samples = []
    checks = []
    for r, n in enumerate(data.RUNS[5:]):
        for j, env in enumerate(("usual", "shifted")):
            columns = []
            for t, s in enumerate(("alarm", "fourth")):
                tag = f"{n}/{env}/{s}/all"
                for key, rows, d, pairs in panel:
                    gain = values(d, pairs, r, t)
                    w = d["weight"][r + 5, t, 0]
                    jack = np.concatenate(
                        [
                            group(
                                e[r, t, h : h + 32], gain[:, h : h + 32], w[h : h + 32]
                            )
                            for h in range(j * 128, j * 128 + 128, 32)
                        ],
                        1,
                    )
                    ref = np.array(
                        [rows[tag][score.METHODS.index(name)] for name in METHODS]
                    )
                    checks.extend(abs(jack.mean(1) - ref))
                    for k, name in enumerate(CONTROLS, 1):
                        col = jack[0] - jack[k]
                        checks.append(abs(col.mean() - (ref[0] - ref[k])))
                        columns.append(col)
                        labels.append(f"{key}/{n}/{env}/{s}/{name}")
            x = np.stack(columns, -1)
            assert x.shape == (128, 36)
            counts = np.random.default_rng(SEEDS[2 * r + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            estimates.extend(x.mean(0))
            samples.append(counts.reshape(20000, 128) @ x / 128)
    assert len(checks) == 312 and max(checks) < 1e-15
    points = np.array(estimates)
    draws = np.column_stack(samples)
    assert draws.shape == (20000, 144)
    critical, low = simultaneous.simultaneous(points, draws)
    errors = draws.std(0, ddof=1)
    contrasts = {
        label: {
            "mean": float(points[i]),
            "se": float(errors[i]),
            "lower": None if low is None else float(low[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "run": 3400,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "contrasts": contrasts,
        "sources": [data.sha(path) for path in (cause.REF, downside.REF, SOURCE)],
        "maxError": float(max(checks)),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
