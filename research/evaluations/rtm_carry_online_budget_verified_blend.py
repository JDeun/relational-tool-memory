"""R4665-4676. Add a single read to an ensemble with shared evidence and clock."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_verified_score as source
import torch

train = source.train
prior = source.previous
ROOT = train.ROOT
REGISTER = "66f13b92b0c9ee74b2d8bb6481eac4cf98d4c90f"
REPORT = ROOT / "rtm-autoresearch-4664-verified-score.json"
METHODS = (
    "internal",
    "off",
    "direct",
    "untied",
    "mlp",
    "linearized",
    "mixed",
    "ensemble",
    "ensembleMixed",
    "singleInternal",
    "first",
    "fixed",
)
SEEDS = tuple(range(467601, 467607))
SELECT = (0, 5, 1, 6, 3, 4, 2)


def coefficients(scores):
    assert scores.shape[:2] == (5, 7) and not scores[:, 5].any()
    # Separate slopes below and above zero. Do not average the raw logits.
    parts = np.stack([scores.clip(max=0), scores.clip(min=0)], -1)
    e = parts[:, [1, 6, 3]].mean((0, 1))
    m = parts[:, 2].mean(0)
    return parts, e, (3 * e + m) / 4


def gains(panel, i, t, table, cap, features, signals, terms):
    n, p, q, _w, y, v, *_ = panel
    a = p[t]
    with np.load(train.state.path(i + 5)) as z:
        steps, flips = z["steps"], z["flips"]
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    ab, ba = prior.score.study.cross_predictions(i)[:, t]
    move, active, key = prior.fit.cells(a, q[t], ab, ba, u, v)
    loc = source.index(features, n, t, u, v)
    side = (move < 0).astype(int)
    time = np.arange(64)
    late = (v > u)[:, None, None] & (time >= v[:, None, None])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    start = np.minimum(
        table[2 * (age + 64 * late) + (move > 0)], np.where(active, cap[key], 1.0)
    )

    def expand(c):
        right = c[loc, side]
        return start + start * right[..., 0] + (1 - start) * right[..., 1]

    parts, e, m = terms
    erate = expand(e)
    mrate = expand(m)
    # Construct each prediction independently before averaging.
    arithmetic = np.zeros_like(a)
    mix = np.zeros_like(a)
    for seed in signals:
        for k in (1, 6, 3, 2):
            s = seed[k, loc, side]
            rate = start * (1 - abs(s)) + s.clip(min=0)
            if k == 2:
                mix += (a + move * rate) / 5
            else:
                arithmetic += (a + move * rate) / 15
    errors = [
        abs(arithmetic - (a + move * erate)).max(),
        abs((3 * arithmetic + mix) / 4 - (a + move * mrate)).max(),
    ]
    result = np.zeros((len(METHODS), *a.shape))
    checks = []
    for seed, raw in zip(parts, signals, strict=True):
        rates = np.stack(
            [expand((3 * e + seed[k]) / 4) for k in SELECT]
            + [erate, mrate, expand(seed[0]), np.zeros_like(a), np.ones_like(a)]
        )
        assert rates.min() >= -1e-15 and rates.max() <= 1 + 1e-15
        pred = a + rates * move
        for j, k in enumerate(SELECT):
            z = raw[k, loc, side]
            rate = start * (1 - abs(z)) + z.clip(min=0)
            errors.append(abs(pred[j] - (3 * arithmetic + a + move * rate) / 4).max())
        assert abs(np.where(time < u[:, None, None], pred - a, 0)).max() < 1e-14
        check = prior.fit.route.prior.trace.prefix.audit(
            np.moveaxis(pred, 0, -1), steps, flips
        )
        assert check[0] > 0 and check[1] < 1e-10
        checks.append(check)
        gain = (y[:, None] - a) ** 2 - (y[:, None] - pred) ** 2
        errors.append(
            abs(gain - (2 * (y[:, None] - a) - rates * move) * rates * move).max()
        )
        result += gain / len(signals)
    assert max(errors) < 3e-15
    return result, [checks[0][0], max(e for _, e in checks), float(max(errors))]


def cost():
    inputs = [train.path(seed).with_suffix(".json") for seed in train.SEEDS]
    times = [json.loads(p.read_text()) for p in inputs]
    extra = json.loads(train.TIMES.read_text())
    result = {}
    for index, field in enumerate(("fit", "read")):
        core = min(t[field]["internal"] for t in times)
        components = {
            k: sum(t[field][k] for t in times) for k in ("direct", "mlp", "mixed")
        }
        components["untied"] = sum(
            extra[str(seed)]["untied"][index] for seed in train.SEEDS
        )
        full = sum(components.values())
        assert min(components.values()) > 0 and core > 0
        result[field] = {
            "minInternal": core,
            "costs": components,
            "full": full,
            "within": full <= core,
        }
    result["sources"] = {p.name: source.sha(p) for p in [*inputs, train.TIMES]}
    return result


def report(check):
    if check:
        assert source.sha(source.SOURCE) == source.LOCK
        _, (features, table, signals, limits, _), _, _, _ = prior.inputs(False)
        ref = json.loads(source.SOURCE.read_text())
        cap = limits[0]
    else:
        ref = json.loads(REPORT.read_text())
        _, (_, table, _, cap, features, signals), hashes, files = source.inputs(False)
        assert hashes == ref["inputs"] and files == ref["weights"]
    signals = signals[:, :7]
    terms = coefficients(signals)

    def validate(tag, row):
        return float(abs(row[9:] - np.asarray(ref["rows"][tag])[[0, 7, 8]]).max())

    d = prior.paired.evaluate(
        METHODS,
        SEEDS,
        lambda p, i, t: gains(p, i, t, table, cap, features, signals, terms),
        validate,
    )
    assert len(d["tests"]) == 132
    if check:
        print("R4616 and forecast averaging", d["maxError"], np.max(d["prefix"], 0))
    else:
        print(
            json.dumps(
                {
                    "run": 4676,
                    "registration": REGISTER,
                    "source": source.sha(REPORT),
                    "timing": cost(),
                    **d,
                },
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
