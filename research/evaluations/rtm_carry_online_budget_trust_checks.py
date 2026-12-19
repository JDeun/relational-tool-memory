"""R3296. Falsify future dependence and recheck predictions without deduplication."""

import json

import numpy as np
import rtm_carry_online_budget_trust_score as score
import torch

fit = score.fit
data = fit.data
PATH = data.root / "rtm-autoresearch-3296-trust-score.json"


def invariance(d, rows):
    # Alter every forecast except the one visible at reply time, scramble
    # the next observation's absolute date while preserving its availability.
    times = np.arange(64)
    u = d["arrival"][:, None, :, None, None]
    first, second = [np.where(times == u, d[k], 1 - d[k]) for k in ("first", "second")]
    changed = np.where(d["nextStep"] <= d["arrival"], d["arrival"], d["arrival"] + 1)
    rebuilt = fit.features(
        fit.request.inputs(), first, second, d["arrival"], changed, d["corrected"]
    )
    np.testing.assert_array_equal(rows, rebuilt)
    held = d["targets"].copy()
    held[5:] = ~held[5:]
    train = fit.training(d, rows)
    altered = fit.training({**d, "targets": held}, rows)
    for v, w in zip(train, altered, strict=True):
        assert torch.equal(v, w)
    p = d["first"][:5]
    q = d["second"][:5]
    rng = np.random.default_rng(329601)
    alpha = rng.uniform(size=p.shape[:-1])
    y = d["targets"][:5, None, :, None]
    gain = (p - y) ** 2 - ((1 - alpha[..., None]) * p + alpha[..., None] * q - y) ** 2
    actual = (d["weight"][:5, :, 0] * gain.sum(-1)).reshape(2560, 9)
    t = alpha.reshape(2560, 9)
    np.testing.assert_allclose(
        actual, train[1].numpy() * t - train[2].numpy() * t**2, atol=1e-14, rtol=0
    )


def verify():
    d, rows = fit.inputs()
    invariance(d, rows)
    if not PATH.exists():
        print("training, causality and held-out target checks passed")
        return
    doc = json.loads(PATH.read_text())
    assert doc["weights"] == data.sha(fit.PATH)
    rates, _, _ = score.read(fit.PATH, rows)
    # Re-evaluate the two explicit control networks from the raw features.
    x = rows[5:].reshape(-1, 2, 8)
    with np.load(fit.PATH) as z:
        w = z["w_direct"]
        interaction = (x[:, 0] @ w[0]) * (x[:, 1] @ w[1])
        raw = interaction[:, ::2] - interaction[:, 1::2]
        manual = raw[:, 3] - raw.mean(-1)
        w = z["w_mlp"]
        mlp = (
            np.tanh(x.reshape(-1, 16) @ w[:112].reshape(16, 7) + w[112:119])
            @ w[119:126]
            + w[126]
        )
        for k, value in (("direct", manual), ("mlp", mlp)):
            np.testing.assert_allclose(
                value, z[k][z["index"]].ravel(), rtol=0, atol=1e-11
            )
    errors = []
    for r, n in enumerate(data.RUNS[5:]):
        for t, s in enumerate(data.primary.SCHEDULES):
            i = r + 5
            p, q = d["first"][i, t], d["second"][i, t]
            y = d["targets"][i, :, None]
            gains = []
            for a in rates[:, r, t]:
                mixed = (1 - a[..., None]) * p + a[..., None] * q
                gains.append(
                    np.einsum(
                        "hp,hpt->ht",
                        d["weight"][i, t, 0],
                        (p - y) ** 2 - (mixed - y) ** 2,
                    )
                )
            for j, env in enumerate(data.primary.gate.prior.ENVS):
                mask = np.arange(256) // 128 == j
                for name, phase in zip(data.PHASES, d["masks"][i], strict=True):
                    key = f"{n}/{env}/{s}/{name}"
                    observed = [v[phase & mask[:, None]].mean() for v in gains]
                    errors.extend(abs(np.array(observed) - doc["rows"][key]))
    assert len(errors) == 384 and max(errors) < 1e-15
    print("invariance, direct and MLP checked, scores", len(errors), "max", max(errors))


if __name__ == "__main__":
    verify()
