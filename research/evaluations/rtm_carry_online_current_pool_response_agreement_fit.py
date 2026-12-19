"""R2931–2938. Learn a bounded, separate adjustment for verified agreements."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_limits as bounds
import torch

prev, read, old = bounds.prev, bounds.read, bounds.old
fit = read.fit
MODELS = (*fit.FIT, "relationOff")
SEED = 293301
TRIALS = tuple(read.panels.TRIALS)
ORDER = tuple((name, mode) for name in MODELS for mode in ("original", "learned"))


def prepare(n, lock, ids, methods, scalar, index):
    pred, _ = prev.prev.forecasts(n, methods, scalar, index)
    y, masks = bounds.outcomes(n, lock, ids)
    d, stops, pair, live, combined, stats = read.load(n)
    j = read.panels.archive.inputs(n)[3]
    b = d["base"]
    common = fit.fixed()
    signal = []
    for name in MODELS:
        v = methods[name][0][index]
        signal.append(v[..., 0, :] - v[..., 1, :])
    h, p = np.indices((256, 9))
    out = []
    for t, stop in enumerate(stops):
        pos = h, p, stop
        selected = j[pos]
        wrong = (d["flips"] >> selected) & 1
        np.testing.assert_array_equal(pair[pos][..., 0, 1, 3], wrong)
        columns, f, active = fit.train.features(
            b, d["verified"][h, p, selected], d["steps"][h, stop], stop, wrong
        )
        _, x, _ = fit.base.prior.features(columns, b, f, stats[pos], combined[pos])
        eligible = (wrong[..., None] == 0) & live[pos]
        assert (eligible <= active).all()
        a = fit.base.withhold(
            torch.from_numpy(x[..., 15]), torch.from_numpy(x) @ common
        ).numpy()
        raw = dict(zip(prev.prev.NAMES, pred[t], strict=True))
        np.testing.assert_allclose(
            fit.prior.prediction(a, b, f), raw["relationOff"], rtol=0, atol=1e-13
        )
        original = np.stack(
            [np.where(wrong[..., None], raw[k], raw["relationOff"]) for k in MODELS],
            axis=2,
        )
        z = np.stack([s[pos] for s in signal], axis=2)
        assert not z[:, :, -1].any()
        change = eligible * a * (1 - a) * (b - f)
        # Common residual on every eligible row. Ineligible rows have zero derivative.
        out.append((x, z, change, raw["relationOff"] - y[:, None], original))
    x, z, change, residual, original = (
        np.stack(a, axis=1) for a in zip(*out, strict=True)
    )
    assert x.shape == (256, 2, 9, 64, 20) and z.shape == (256, 2, 9, 6, 4)
    return (x, z, change, residual), (original, b, y, masks, d["steps"], d["flips"])


def adjust(x, z, theta):
    # One independent set of 4 x 20 coefficients for each trainable reader.
    factors = torch.einsum("...mi,mij->...mj", z, theta)
    return torch.tanh(torch.einsum("...tj,...mj->...mt", x, factors))


def train(data, held):
    assert len(data) == 5 and held in range(5)
    folds = [k for k in range(5) if k != held]
    rows = [data[k][0] for k in folds]
    x, z, change, target = (
        torch.from_numpy(np.concatenate(c)) for c in zip(*rows, strict=True)
    )
    z = z[:, :, :, :-1]
    theta = torch.zeros((5, 4, 20), dtype=x.dtype, requires_grad=True)
    adam = torch.optim.Adam([theta], lr=0.01)
    weight = torch.from_numpy(old.W)
    order = np.random.default_rng(SEED).permutation(len(x))
    assert len(x) == 1024 and len(np.unique(order)) == 1024
    losses = []
    for ids in order.reshape(-1, 64):
        adam.zero_grad(set_to_none=True)
        out = adjust(x[ids], z[ids], theta)
        err = target[ids].unsqueeze(-2) + change[ids].unsqueeze(-2) * out
        # Omitting the ineligible constant does not change the gradient.
        loss = torch.einsum("hspmt,p->m", err.square(), weight) / (64 * 2 * 64)
        loss.sum().backward()
        assert theta.grad.isfinite().all()
        adam.step()
        losses.append(loss.detach().numpy())
    weights = theta.detach().numpy()
    assert np.isfinite(weights).all() and (np.abs(weights).max((1, 2)) > 0).all()
    return weights, {
        "trained": [TRIALS[k] for k in folds],
        "theta": weights.tolist(),
        "loss": np.stack(losses).tolist(),
    }


def evaluate(fold, w):
    (x, z, change, _), (original, b, y, masks, steps, flips) = fold
    # Removing relation memory zeroes the signal, even with the internal head.
    theta = np.concatenate([w, w[:1]])
    offset = adjust(
        torch.from_numpy(x), torch.from_numpy(z), torch.from_numpy(theta)
    ).numpy()
    adjusted = original + change[..., None, :] * offset
    np.testing.assert_array_equal(adjusted[:, :, :, -1], original[:, :, :, -1])
    expected = np.tanh(
        np.einsum("hspmj,hsptj->hspmt", np.einsum("hspmi,mij->hspmj", z, theta), x)
    )
    np.testing.assert_allclose(offset, expected, rtol=0, atol=1e-12)
    preds = np.stack([original, adjusted], axis=-2)
    assert preds.min() >= -1e-11 and preds.max() <= 1 + 1e-11
    checks = []
    for t in range(2):
        out = preds[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.score.trial.prefix.audit(out, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    raw = (b - y[:, None]) ** 2
    cost = (preds - y[:, None, None, None, None, :]) ** 2
    gain = raw[:, None, :, None, None, :] - cost
    score = np.einsum("hspmkt,p->smkht", gain, old.W)
    return np.einsum("smkht,lht->smklh", score, masks), masks.sum(-1), checks


def report(lock):
    path = bounds.ROOT / "rtm-autoresearch-2919-causes.json"
    assert fit.model.sha(path) == lock
    source = json.loads(path.read_text())
    baseline = bounds.ROOT / "rtm-autoresearch-2769-verification.json"
    assert fit.model.sha(baseline) == old.BASELINE
    hashes = json.loads(baseline.read_text())["hashes"]
    methods, scalar, idx, _ = prev.prev.material(prev.skip.LOCK)
    ids = set()
    data = []
    for i, n in enumerate(TRIALS):
        data.append(prepare(n, hashes[i], ids, methods, scalar, idx[i]))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    scores = []
    fits = {}
    for i, n in enumerate(TRIALS):
        w, info = train(data, i)
        assert n not in info["trained"]
        a, b, info["checks"] = evaluate(data[i], w)
        scores.append((a, b))
        fits[str(n)] = info
        print("held", n, file=sys.stderr, flush=True)
    num, den = (np.stack(v) for v in zip(*scores, strict=True))
    results = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(old.cohorts.SCHEDULES):
            for r, phase in enumerate(bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                size = den[:, r, sl].sum(-1)
                a = num[:, t, :, :, r, sl].sum(-1)
                assert size.min() > 0
                mean = a.sum(0) / size.sum()
                for k, label in ((0, "gated"), (1, "gatedDirect"), (-1, "relationOff")):
                    assert (
                        abs(mean[k, 0] - source["rows"][key]["means"][label]["none"])
                        < 1e-13
                    )
                results[key] = {
                    "means": {
                        f"{k}/{mode}": float(x)
                        for (k, mode), x in zip(ORDER, mean.ravel(), strict=True)
                    },
                    "byTrial": (a / size[:, None, None]).tolist(),
                }
    return {
        "run": 2938,
        "source": lock,
        "seed": SEED,
        "ids": len(ids),
        "trials": TRIALS,
        "models": MODELS,
        "folds": fits,
        "rows": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
