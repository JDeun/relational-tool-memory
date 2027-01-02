"""R5343. Attribute mixed-filter gains to duration assumptions and verification."""

import json

import numpy as np
import rtm_carry_online_budget_duration_reweight as direct
import torch

REG = "1e96617787d7ffbf381e1e12e36e7ba3df5c8262"
LOCK = "1ab2687eae14a15c1dfb2868e9122f84eb347b76c9afd1903d8bf4b13f18ba73"
NAMES = (
    "durationFirst",
    "checkStandard",
    "checkMixed",
    "durationBoth",
    "interaction",
    "duration",
    "check",
    "difference",
)
f, prior = direct.f, direct.prior


def effects(standard, mixed, y):
    if not (
        standard.shape == mixed.shape == (2, len(y))
        and y.ndim == 1
        and np.isin(y, [0, 1]).all()
        and all(((v >= 0) & (v <= 1)).all() for v in (standard, mixed))
    ):
        raise ValueError("Expected two forecasts for each binary target")
    l1, l2 = (standard - y) ** 2
    m1, m2 = (mixed - y) ** 2
    a, b, c, d = l1 - m1, l1 - l2, m1 - m2, l2 - m2
    duration, check = (a + d) / 2, (b + c) / 2
    for left, right in (
        (c - b, d - a),
        (a + c, l1 - m2),
        (b + d, l1 - m2),
        (duration + check, l1 - m2),
        (duration - check, l2 - m1),
    ):
        np.testing.assert_allclose(left, right, atol=1e-12, rtol=0)
    return np.stack([a, b, c, d, c - b, duration, check, duration - check])


def measure(data, t, obs, y):
    h, b, q = obs[0]
    long = data[0][0, :, t][:, h, b, q]
    mixed = data[2][:, t][:, h, b, q]
    return effects(long, mixed, y)


def summarize(test, baseline):
    assert test["hashes"] == baseline["hashes"] and test["source"] == baseline["source"]
    error = 0.0
    for k in test["blocks"]:
        np.testing.assert_array_equal(test["counts"][k], baseline["counts"][k])
        for item in ("blocks", "gains"):
            v = np.array(test[item][k])
            plain = np.array(baseline[item][k])
            error = max(error, float(abs(plain - v[..., :8]).max()))
            for i, j in ((0, 2), (1, 3), (5, 6)):
                error = max(
                    error,
                    float(abs(v[..., 8 + i] + v[..., 8 + j] - plain[..., 7]).max()),
                )
    assert error < 1e-12, error
    keys = [[e + "/" + s + "/initial" for s in f.SCHEDULES] for e in direct.risk.ENVS]
    x = np.stack([[test["blocks"][k] for k in row] for row in keys])[..., 8:]
    x = x.transpose(0, 2, 1, 3).reshape(2, 4, 4, 2, 8)
    avg, se, ok, c = prior.simultaneous(x)
    assert avg.size == 32
    results = {}
    for e, row in enumerate(keys):
        for t, k in enumerate(row):
            results[k] = {}
            for j, m in enumerate(NAMES):
                ix = e, t, j
                a, d = avg[ix], c * se[ix]
                results[k][m] = [
                    float(a),
                    float(a - d) if ok[ix] else None,
                    float(a + d) if ok[ix] else None,
                ]
    stronger = bool((ok[1, :, -1] & (avg[1, :, -1] > c * se[1, :, -1])).all())
    return {
        "results": results,
        "critical": c,
        "largerDurationShifted": stronger,
        "error": error,
    }


def report(path=f.ROOT / "rtm-autoresearch-5340-duration-reweight.json"):
    assert f.pred.sha(path) == LOCK
    baseline = json.loads(path.read_text())["test"]
    test = direct.score(
        False, direct.evidence.ROOT, direct.reference(), additional=measure
    )
    out = summarize(test, baseline)
    return {
        "run": 5343,
        "registration": REG,
        "reference": LOCK,
        "methods": [*direct.NAMES, *NAMES],
        "windows": direct.WINDOWS,
        "test": test,
        "exploratory": True,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        **out,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
