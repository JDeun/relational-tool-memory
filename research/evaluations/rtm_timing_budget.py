"""R1128–29. Full-information relaxation and prefix-safe rolling Brier budget."""

import numpy as np
import rtm_timing_information as info
import rtm_timing_swap as swap
import torch

study = info.study
eps = study.EPS
score, b, digest = study.score, study.b, study.digest
PATH = study.trial.archive(1129)


def bound(law, amount=eps):
    _, pi, d, h = info.factors(law)
    D = abs(d)

    def expected(v):
        return float((pi * v).sum(-1).mean())

    def optimize(price):
        x = np.maximum(0.0, D - price * h) / (1 + price)
        return x, expected(x * (x + 2 * h))

    assert amount > 0
    price = 0.0
    x, cost = optimize(price)
    if cost > amount:
        lo, hi = 0.0, 1.0
        while optimize(hi)[1] > amount:
            hi *= 2.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if optimize(mid)[1] > amount:
                lo = mid
            else:
                hi = mid
        price = hi
        x, cost = optimize(price)
    gain = expected(x * (2 * D - x))
    ceiling = amount * price + expected(np.maximum(0.0, D - price * h) ** 2) / (
        1 + price
    )
    fixed = info.signal(pi, d, h, amount)[1].mean()
    assert fixed - 1e-12 <= gain <= expected(d * d) + 1e-12
    assert cost <= amount + 1e-12 and abs(gain - ceiling) < 1e-12
    return {
        "lambda": price,
        "cost": cost,
        "value": gain,
        "dual": ceiling,
        "fixed": float(fixed),
        "possible": bool(ceiling >= info.TARGET),
    }


def policy(law, proposed, cap=np.inf):
    assert proposed.shape == law.shape[:-2] and cap >= 1
    assert proposed.min() >= 0 and proposed.max() <= 1
    p, _, d, _ = info.factors(law)
    delta = proposed - p
    h = np.maximum(0, (-np.sign(delta)[..., None] * d).max(-1))
    balance = np.zeros_like(p[..., 0])
    out = np.empty_like(p)
    costs = np.empty_like(p)
    for j in range(p.shape[-1]):
        balance += eps
        available = np.minimum(balance, cap * eps)
        penalty = h[..., j]
        radius = available / (np.sqrt(available + penalty**2) + penalty)
        step = np.clip(delta[..., j], -radius, radius)
        out[..., j] = p[..., j] + step
        costs[..., j] = step * step + 2 * abs(step) * penalty
        balance -= costs[..., j]
        assert balance.min() >= -1e-12
    slack = eps * np.arange(1, p.shape[-1] + 1) - costs.cumsum(-1)
    assert slack.min() >= -1e-12 and out.min() >= 0 and out.max() <= 1
    np.testing.assert_allclose(balance, slack[..., -1], atol=1e-12, rtol=0)
    return out, costs


def prepare():
    _, x = study.trial.read()
    law = x.numpy().reshape(*study.trial.replay.shape, 3, 2)
    fixed = b.fresh.read(study.PATH)
    assert digest(fixed) == swap.LIMIT
    relaxation = {
        k: bound(arr) for k, arr in zip(score.direct.phases.IDS, law, strict=True)
    }
    outputs, stats = {}, {}
    for run, lock in score.LOCKS.items():
        doc = b.fresh.read(study.trial.archive(run))
        assert digest(doc) == lock
        for n, v in doc["predictions"].items():
            if not n.endswith("_both"):
                continue
            k = f"r{run}_{n}"
            proposal = np.array(v)
            np.testing.assert_allclose(
                policy(law, proposal, 1)[0],
                fixed["predictions"][k + "_direction"],
                atol=1e-12,
                rtol=0,
            )
            for name, limit in (("roll", np.inf), ("four", 4)):
                a, cost = policy(law, proposal, limit)
                other, _ = policy(law[..., ::-1], 1 - proposal, limit)
                np.testing.assert_allclose(a + other, 1, rtol=0, atol=1e-10)
                label = k + "_" + name
                outputs[label] = a.tolist()
                stats[label] = {
                    "overSingle": int((cost > eps + 1e-12).sum()),
                    "max": float(cost.max()),
                    "mean": float(cost.mean()),
                    "peakPrefixAverage": float(
                        (cost.cumsum(-1) / np.arange(1, 65)).max()
                    ),
                }
    assert len(outputs) == 14
    return {
        "runs": [1128, 1129],
        "source": swap.LIMIT,
        "relaxation": relaxation,
        "costs": stats,
        "predictions": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    print(doc["relaxation"])
    b.fresh.write(PATH, doc)
    print(digest(doc))
