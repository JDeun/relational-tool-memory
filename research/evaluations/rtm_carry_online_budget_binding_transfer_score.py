"""R5278. Exploratory transfer of the frozen R5268 correction to R5264 records."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_transfer as transfer
import rtm_carry_online_budget_cause_residual as prior
import rtm_carry_online_budget_variance_trial as trial
import torch

f = trial.forecast
ARMS = f.CANDIDATES
SEEDS = (527801, 527802)
DRAWS = 20000
PRIMARY = f.ROOT / "rtm-autoresearch-5264-variance-trial.json"


def panel(i, doc, labels, values, qwen, gemma):
    # Repeat Qwen R4388 in both passes as a numerical control.
    g, terms = prior.panel(i, doc, labels, values, qwen)
    pair = qwen[:, [0, 0]].copy()
    pair[:, 1, :, 0] = gemma
    with patch.object(prior.prior, "MODELS", (0, 1)):
        h, extra = prior.panel(i, doc, labels, values, pair)
    np.testing.assert_array_equal(terms[:, :, :, 0], extra[:, :, :, 0])
    np.testing.assert_array_equal(terms[:, :, :, 0, 1], extra[:, :, :, 1, 1])
    guards = {}
    for key, z in g.items():
        np.testing.assert_array_equal(z[0], h[key][0])
        np.testing.assert_array_equal(z[0][1], h[key][1][1])
        guards[key] = [z[0], h[key][1], z[1]]
    return guards, np.concatenate((extra, terms[:, :, :, 1:]), axis=3)


def bands(data):
    assert data.shape == (4, 2, 128, 2, 3, 7)
    means = []
    samples = []
    for e, seed in enumerate(SEEDS):
        x = data[:, e].reshape(512, -1)
        counts = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (DRAWS, 16))
        means.append(x.mean(0).reshape(2, 3, 7))
        samples.append((counts.reshape(DRAWS, 512) @ x / 512).reshape(DRAWS, 2, 3, 7))
    mu = np.concatenate(means)
    draws = np.concatenate(samples, axis=1)
    mu = np.concatenate([mu, mu.mean(0, keepdims=True)])
    draws = np.concatenate([draws, draws.mean(1, keepdims=True)], axis=1)
    assert draws.shape == (DRAWS, 5, 3, 7)
    se = draws.std(axis=0, ddof=1)
    valid = (se > 0) & (np.ptp(draws, axis=0) > 0)
    z = np.divide(abs(draws - mu), se, out=np.zeros_like(draws), where=valid)
    critical = float(np.quantile(z.max((1, 2, 3)), 0.95, method="higher"))
    return mu, se, valid, critical


def summary(guards, data, reference):
    averages = {k: np.mean([row[k] for row in guards], axis=0) for k in guards[0]}
    keys = [f"{e}/{t}/all" for e in prior.ENVS for t in f.SCHEDULES]
    mu, se, valid, c = bands(data)
    errors = []
    results = {}
    decisions = {}
    for j, arm in enumerate(ARMS):
        losses = np.stack([v[j] for k, v in averages.items() if k not in keys])
        assert losses.shape == (20, 2)
        wins = 0
        for i, key in enumerate([*keys, "pooled"]):
            if i < 4:
                old = dict(
                    zip(
                        reference["methods"],
                        reference["means"][key]["means"][j],
                        strict=True,
                    )
                )
                z = averages[key][j]
                errors.extend(abs(mu[i, j, :2] - (z - old["odds"])))
                errors.extend(
                    abs(
                        mu[i, j, 5:] - (z - np.array([old[k] for k in prior.run.KINDS]))
                    )
                )
                errors.append(abs(mu[i, j, 2] - (z[0] - z[1])))
                idx = [0, 2, 3, 5]
                wins += int(
                    (valid[i, j, idx] & (mu[i, j, idx] > c * se[i, j, idx])).sum()
                )
            stats = {}
            for k, metric in enumerate(prior.METRICS):
                val = float(mu[i, j, k])
                delta = float(c * se[i, j, k])
                stats[metric] = {
                    "estimate": val,
                    "lo": val - delta if valid[i, j, k] else None,
                    "hi": val + delta if valid[i, j, k] else None,
                }
            results.setdefault(key, {})[arm] = stats
        count = (losses < -1e-14).sum(0).tolist()
        decisions[arm] = {
            "bounds": wins,
            "losses": count,
            "pass": wins == 16 and count[0] == 0,
        }
    assert max(errors) < 1e-12
    return {
        "maxError": float(max(errors)),
        "valid": int(valid.sum()),
        "critical": c,
        "means": {k: v.tolist() for k, v in averages.items()},
        "results": results,
        "decisions": decisions,
        "transfer": all(decisions[name]["pass"] for name in ARMS[:2]),
    }


def report():
    ref = json.loads(PRIMARY.read_text())
    entries, key, docs = trial.seal.load()
    assert key == ref["seal"] and ref["candidates"] == list(ARMS)
    with trial.trial_context():
        head, files, labels = trial.prior.outcomes(entries, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    gemma, meta = transfer.verify()
    guards, rows = [], []
    with np.load(transfer.QWEN) as reads:
        for i, (doc, lab) in enumerate(zip(docs, labels, strict=True)):
            qwen = transfer.validate_qwen(i, reads)
            values = f.duration.verify(i)
            g, r = panel(i, doc, lab, values, qwen, gemma[i])
            guards.append(g)
            rows.append(r)
            print(i, file=sys.stderr, flush=True)
    data = np.stack(rows)
    return {
        "run": 5278,
        "exploratory": True,
        "seal": key,
        "primary": f.pred.sha(PRIMARY),
        "qwen": f.pred.sha(transfer.QWEN),
        "gemma": meta["sha256"],
        "metrics": prior.METRICS,
        "arms": ARMS,
        "seeds": SEEDS,
        "kinds": prior.run.KINDS,
        "draws": DRAWS,
        "panels": guards,
        "jack": data.tolist(),
        **summary(guards, data, ref),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
