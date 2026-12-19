"""R3263–3268. Replay fixed reliance levels on six older trials without tuning."""

import json

import numpy as np
import rtm_carry_online_budget_reliance as fit
import torch

a = fit.a
primary = fit.p
root = fit.trial.ROOT
reference = root / "rtm-autoresearch-3226-second-bounded.json"
source = root / "rtm-autoresearch-3262-reliance.json"
FIXED = np.array([1.0, 0.0, 1.0, 0.75])
LEVELS = np.stack([np.ones(4), np.full(4, 0.2), FIXED])


def expected(baseline, i, tag, policy):
    if i == 5:
        return baseline["pilot"]["rows"][tag]["mean"][policy]
    return baseline["five"]["rows"][tag]["byTrial"][i][baseline["names"].index(policy)]


def evaluate(batch, z, baseline, i):
    doc, steps, flips, _, first, one, y, masks = batch
    assert (first < 4).all()
    out = {k: {} for k in fit.POLICIES}
    for t, schedule in enumerate(primary.SCHEDULES):
        second = doc["pairs"][t, :, :, 5]
        probs = fit.allocation(z[:, t])
        b, square = fit.contributions(one[t], second, y, steps, flips, probs)
        gain = b @ LEVELS.T - square @ (LEVELS**2).T
        # Explicit time switch, without using the quadratic coefficients.
        after = np.arange(64) >= steps[:, 6, None, None]
        alpha = np.where(after, 0.75 * ((flips[..., None] >> 5) & 1), 1.0)
        q = one[t] + alpha * (second - one[t])
        g = (one[t] - y[:, None]) ** 2 - (q - y[:, None]) ** 2
        actual = np.einsum("khp,hpt->kht", probs, g)
        np.testing.assert_allclose(actual, gain[..., 2], atol=1e-15, rtol=0)
        for j, env in enumerate(primary.gate.prior.ENVS):
            sl = slice(j * 128, j * 128 + 128)
            for name, m in masks.items():
                tag = f"{env}/{schedule}/{name}"
                assert m[sl].any()
                for h, k in enumerate(fit.POLICIES):
                    row = gain[h, sl][m[sl]].mean(0)
                    assert abs(row[0] - expected(baseline, i, tag, k)) < 1e-15
                    out[k][tag] = row.tolist()
    return out


def summarize(data, policy):
    passed = []
    averages = []
    guards = []
    for run, result in data.items():
        rows = result[policy]
        means = np.array([v for k, v in rows.items() if k.endswith("/all")])
        safe = np.array([v for k, v in rows.items() if not k.endswith("/all")])
        assert means.shape == (4, 3) and safe.shape == (20, 3)
        if (
            (means[:, 2, None] > means[:, :2]).all()
            and (means[:, 2] > 0).all()
            and (safe[:, 2] >= 0).all()
        ):
            passed.append(run)
        averages.append(means)
        guards.append(safe)
    x = np.concatenate(averages)
    return {
        "pass": passed,
        "positive": (x > 0).sum(0).tolist(),
        "wins": (x[:, 2, None] > x[:, :2]).sum(0).tolist(),
        "losses": (np.concatenate(guards) < 0).sum(0).tolist(),
        "average": x.mean(0).tolist(),
    }


def report():
    sha = fit.seal.sha
    assert (
        sha(source)
        == "977c54674ad9cf43713ddc2aadb5f27860aa1c9147c2c00fa680fe523b9825b0"
    )
    assert (
        sha(reference)
        == "eb864ee5acba12ccb22855dbc502c53cbf0c0e7cb2230b3f880a0a2dbaa18813"
    )
    for row in json.loads(source.read_text())["policies"].values():
        np.testing.assert_array_equal(row["bestProtected"], FIXED)
    baseline = json.loads(reference.read_text())
    z, _, _ = fit.trial.bounded.inputs(baseline["input"])
    data = {}
    for i, (n, batch) in enumerate(a.trial.study.batches()):
        assert n == baseline["trials"][i]
        data[n] = evaluate(batch, z[i], baseline, i)
    assert len(data) == 6
    wins = {
        run: sum(
            v[2] > table["variance"][tag][2]
            for tag, v in table["internal"].items()
            if tag.endswith("/all")
        )
        for run, table in data.items()
    }
    return {
        "run": 3268,
        "reference": sha(reference),
        "selection": sha(source),
        "levels": ["full", "common20", "fixed"],
        "weights": LEVELS.tolist(),
        "rows": data,
        "internalOverVariance": wins,
        "summary": {k: summarize(data, k) for k in fit.POLICIES},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
