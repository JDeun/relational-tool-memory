"""R1938. One lookup with bounded changes to the direct stopping score."""

import json

import numpy as np
import rtm_carry_delivery_stopping_policy_score as prev
import torch

policy = prev.policy
data = prev.data
study = data.study
run = data.run
LOCK = "cda06b2a45109a4b33fd8c887cdf2faf2bbc4ec1d4004df28e5303edc7d02b35"
SCORE = "bc709cfbc64258596c05cd9d2abae4f700c496bcf2319aca1fb78f40ecfe21d0"
BOUND = "5c2c3e267966a98d0a39062f147a69524c45e890d5d574edefa9e6176d635c48"
RADII = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf)
MODES = (
    "off",
    "half",
    "one",
    "two",
    "four",
    "eight",
    "unbounded",
    "toggle",
    "sameSign",
    "on",
)


def masks(b, s):
    ref = b >= 0
    actual = b + 2 * np.tanh(s) >= 0
    can_stop = []
    can_wait = []
    for r in RADII:
        can_stop.append(b > -r if r else ref)
        can_wait.append(b < r if r else ~ref)
    can_stop.extend((ref | actual, ref | ((s > 0) & (b > -2)), actual))
    can_wait.extend((~ref | ~actual, ~ref | ((s < 0) & (b < 2)), ~actual))
    return np.stack(can_stop), np.stack(can_wait)


def optimize(gain, q, b, s):
    # Columns are received words, grouped by common low bits at each decision.
    n, k = gain.shape
    assert k == 2**n and b.shape == s.shape == (k - 2,)
    take, wait = masks(b, s)
    assert (take | wait).all()
    value = np.broadcast_to(gain[-1] * q, (len(MODES), k))
    for j in reversed(range(n - 1)):
        count = 2 ** (j + 1)
        sl = slice(count - 2, 2 * count - 2)
        now = (gain[j] * q).reshape(-1, count).sum(0)
        later = value.reshape(len(MODES), 2, count).sum(1)
        value = np.maximum(
            np.where(take[:, sl], now, -np.inf), np.where(wait[:, sl], later, -np.inf)
        )
    result = value.sum(1)
    assert np.all(np.diff(result[:7]) >= -1e-12)
    assert result[3] + 1e-12 >= result[8] >= result[7] - 1e-12
    assert result[7] + 1e-12 >= max(result[0], result[9])
    return result


def report():
    doc, base, p, choices = prev.load(LOCK)
    ref_path = data.PATH.with_name("rtm-autoresearch-1935-stopping-policy.json")
    bound_path = data.PATH.with_name("rtm-autoresearch-1932-stopping-bound.json")
    assert data.sha(ref_path) == SCORE and data.sha(bound_path) == BOUND
    ref = json.loads(ref_path.read_text())["rows"]["mixture"]
    earlier = json.loads(bound_path.read_text())["results"]["impact"]
    x = policy.batch()[-1]
    with np.load(policy.PATH, allow_pickle=False) as f:
        s = f["scores"][0]
    b = policy.logits(x, torch.zeros_like(x[..., 1, 5])).numpy()
    assert np.array_equal(b >= 0, x[..., 1, 5].numpy() >= 0.01)
    q = study.trial.scenarios()[-1]
    y = study.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    rows = []
    for i, (_, slot) in enumerate(doc["decisions"]):
        gains, flips = data.bound.suffix(base, p, i, y[i])
        g = np.stack([v[k, run.IDS] for v, k in zip(gains, slot[4:], strict=True)])
        a = optimize(g, q[flips], b[i], s[i])
        np.testing.assert_allclose(
            a[-1], g[choices[0, i], run.IDS] @ q[flips], rtol=0, atol=1e-12
        )
        rows.append(a)
    values = np.stack(rows) / 64
    for i, k in ((0, "adaptive"), (-1, "internal")):
        np.testing.assert_allclose(
            values[:, i].mean(),
            ref["brier"]["mixture"] - ref["brier"][k],
            rtol=0,
            atol=1e-12,
        )
    results = {}
    for i, k in enumerate(MODES):
        diff = values[:, i] - values[:, 0]
        results[k] = {
            "gain": float(diff.mean()),
            "panels": diff.reshape(3, 128).mean(1).tolist(),
        }
    np.testing.assert_allclose(
        results["unbounded"]["panels"], earlier["panels"], atol=1e-12, rtol=0
    )
    return {
        "run": 1938,
        "source": LOCK,
        "score": SCORE,
        "bound": BOUND,
        "development": True,
        "hindsight": True,
        "newTargets": 0,
        "events": int(y.size),
        "results": results,
        "predictionMet": min(results["two"]["panels"])
        >= 0.0005
        > max(results["toggle"]["panels"]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
