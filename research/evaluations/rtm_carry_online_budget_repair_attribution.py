"""R5298. Integrate current randomized checks conditional on simulated past proposals."""

import json

import numpy as np
import rtm_carry_online_budget_repair_consensus as previous
import torch

REG = "5c5924c18716e81766d9000b9b07bfb8fdfc720f"
LOCK = "407618105cfce11eb8ab77cb6342c81bb79a58accf2ccb95bfc7182da98cf54b"
old = previous.old
PAIRS = ("ID", "DD")
WINDOWS = previous.prev.prior.WINDOWS


def joint_accept(x, y, a, b):
    """Pr[threshold_x < a and threshold_y < b], preserving all paired pasts."""
    if x.ndim != 1 or x.shape != y.shape or not len(x) or a.shape != b.shape:
        raise ValueError("Mismatched histories")
    first, i = np.unique(x, return_inverse=True)
    second, j = np.unique(y, return_inverse=True)
    freq = np.zeros((len(first) + 1, len(second) + 1), dtype=int)
    np.add.at(freq, (i + 1, j + 1), 1)
    cum = freq.cumsum(0).cumsum(1)
    return cum[np.searchsorted(first, a), np.searchsorted(second, b)] / len(x)


def integrate(w, r, x, y, u, v):
    assert abs(w.sum() - 16) < 1e-12 and w.shape == x.shape[:2] and x.shape == y.shape
    both = joint_accept(u, v, x[..., 2], y[..., 2]) * (x[..., 3] == y[..., 3])
    mass = w / w.sum()
    false = (1 - r) * np.sum(mass * both[..., 0])
    recovered = (
        r
        / 2
        * sum(np.sum(mass * both[..., i] * (x[..., i, 3] == 3 - i)) for i in [1, 2])
    )
    return np.array([recovered - false, false, recovered])


def thresholds(seen, params):
    table, a, b, cuts = params
    rate = previous.prev.prior.bayes.rates(seen[..., :2], table, a, b)["joint"]
    return cuts[np.rint(1000 * rate).astype(int)]


def conditional(w, inputs, sample, schedule, rules):
    idx, route, u, side = sample
    rates = np.repeat(schedule, 8)
    received = np.where(u < np.repeat(rates, 16), side, 0)
    choices = {}
    bars = {}
    for key, table in inputs.items():
        if key[0] not in ("Qwen4388/internal", "Qwen4388/direct", "Qwen4476/direct"):
            continue
        obs = table[idx, route, received]
        t = thresholds(obs, rules[key])
        pred = np.where(
            obs[..., 2].reshape(old.TRIALS, 16, 16) > t[..., None],
            obs[..., 3].reshape(old.TRIALS, 16, 16),
            0,
        )
        np.testing.assert_array_equal(pred, previous.predict(obs, rules[key]))
        choices[key] = pred.astype(np.int8)
        bars[key] = t
    observed = received.reshape(old.TRIALS, 16, 16)
    replay = {}
    exact = np.zeros((2, 2, 16, 3))
    for p, pair in enumerate(PAIRS):
        rows = []
        for j in range(5):
            a, b = [(previous.model(i, c), j) for i, c in enumerate(pair)]
            x, y = choices[a], choices[b]
            rows.append(previous.measure(previous.agree(x, y), observed, x != y))
            for h, r in enumerate(rates):
                sl = slice(32 * h, 32 * h + 32)
                for m in [0, 1]:
                    t, z = [
                        bars[key][:, h] if m == 0 else rules[key][3][10:11]
                        for key in (a, b)
                    ]
                    exact[m, p, h] += (
                        integrate(w[sl], r, inputs[a][sl], inputs[b][sl], t, z) / 5
                    )
        replay[pair] = np.mean(rows, axis=0)
    return exact, replay


def analyze(blocks):
    out = {}
    for s in ("rare", "fall"):
        vals = blocks[s]
        sl = WINDOWS["all" if s == "rare" else "after"]
        for e in ("usual", "shifted"):
            group = [v for k, v in vals.items() if k.startswith(e + "/")]
            assert len(group) == 2
            by = np.mean(group, axis=0)[:, :, sl]
            delta = by[:, 0] - by[:, 1]
            delta[..., 1] *= -1
            np.testing.assert_allclose(
                delta[..., 0], delta[..., 1:].sum(-1), atol=1e-14, rtol=0
            )
            loo = (delta.sum(1, keepdims=True) - delta) / (delta.shape[1] - 1)
            out[e + "/" + s] = {
                "difference": delta.mean(1).tolist(),
                "excluded": loo.tolist(),
            }
    wins = [
        k
        for k, v in blocks["rare"].items()
        if (v[0, 0, :, 0] - v[0, 1, :, 0]).mean() > 1e-12
    ]
    stable = all(
        np.array(out[e + "/rare"]["excluded"])[0, :, 0].min() > 1e-12
        for e in ("usual", "shifted")
    )
    return {
        "analysis": out,
        "wins": wins,
        "stable": bool(stable),
        "pass": bool(len(wins) == 4 and stable),
    }


@torch.no_grad()
def report():
    p = old.ctx.ROOT / "rtm-autoresearch-5297-repair-consensus.json"
    assert old.transfer.pred.sha(p) == LOCK
    ref = json.loads(p.read_text())
    _, test, rules = previous.prepare()
    out = {s: {} for s in old.SCENARIOS}
    error = 0.0
    for k, (w, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if k.startswith("usual/") else 1])
        for s, schedule in old.SCENARIOS.items():
            out[s][k], replay = conditional(w, data, sample, schedule, rules)
            for name, v in replay.items():
                error = max(error, float(abs(v - ref["results"][k][s][name]).max()))
    assert error < 1e-12
    return {
        "run": 5298,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "metrics": previous.FIELDS[:3],
        "pairs": PAIRS,
        "policies": ["adaptive", "fixed"],
        "differenceFields": ["gain", "avoidedFalse", "extraRecovery"],
        "draws": old.TRIALS,
        "seeds": old.SEEDS,
        "error": error,
        **analyze(out),
        "blocks": {
            s: {k: v.tolist() for k, v in row.items()} for s, row in out.items()
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
