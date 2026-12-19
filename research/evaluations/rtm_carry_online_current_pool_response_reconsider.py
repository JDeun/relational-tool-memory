"""R2945–2950. Cross-fit an agreement head that can reconsider saturated decisions."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_agreement_fit as prior
import torch

prev, read, fit, old = prior.prev, prior.read, prior.fit, prior.old
bounds, MODELS, TRIALS = prior.bounds, prior.MODELS, prior.TRIALS
VARIANTS = ("original", "bounded", "endpoints", "all")
ROOT = bounds.ROOT


def width(a, u, kind):
    """Signed change to the withheld fraction. abs has derivative zero at zero."""
    if kind == "bounded":
        return a * (1 - a) * u
    free = 0.5 * u + (0.5 - a) * u.abs()
    if kind == "all":
        return free
    assert kind == "endpoints"
    return torch.where((a == 0) | (a == 1), free, a * (1 - a) * u)


def load():
    base = ROOT / "rtm-autoresearch-2769-verification.json"
    assert fit.model.sha(base) == old.BASELINE
    hashes = json.loads(base.read_text())["hashes"]
    methods, scalar, index, _ = prev.prev.material(prev.skip.LOCK)
    ids = set()
    data = []
    for i, n in enumerate(TRIALS):
        fold = prior.prepare(n, hashes[i], ids, methods, scalar, index[i])
        (x, _, change, _), _ = fold
        d, stops, pair, live, _, _ = read.load(n)
        j = read.panels.archive.inputs(n)[3]
        h, p = np.indices((256, 9))
        coef = []
        for t, stop in enumerate(stops):
            pos = h, p, stop
            chosen = j[pos]
            valid = (pair[pos][..., 0, 1, 3, None] == 0) & live[pos]
            full = d["verified"][h, p, chosen]
            delta = np.where(valid, d["base"] - full, 0.0)
            assert not (valid & (np.arange(64) < d["steps"][h, stop, None] + 2)).any()
            np.testing.assert_allclose(
                delta, -x[:, t, ..., 8] * valid, atol=1e-13, rtol=0
            )
            design = torch.from_numpy(x[:, t])
            a = fit.base.withhold(design[..., 15], design @ fit.fixed()).numpy()
            np.testing.assert_allclose(
                change[:, t], a * (1 - a) * delta, rtol=0, atol=1e-14
            )
            coef.append((a, delta))
        a, delta = (np.stack(v, axis=1) for v in zip(*coef, strict=True))
        data.append((fold, a, delta))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    return data


def train(data, held, kind):
    assert kind in VARIANTS[2:] and held in range(5)
    rows = []
    for i, row in enumerate(data):
        if i == held:
            continue
        ((x, z, _, target), _), a, delta = row
        rows.append((x, z[:, :, :, :-1], target, a, delta))
    x, z, target, a, delta = (
        torch.from_numpy(np.concatenate(v)) for v in zip(*rows, strict=True)
    )
    assert len(x) == 1024
    theta = torch.zeros((5, 4, 20), dtype=x.dtype, requires_grad=True)
    adam = torch.optim.Adam([theta], lr=0.01)
    losses = []
    for ids in np.random.default_rng(prior.SEED).permutation(len(x)).reshape(-1, 64):
        adam.zero_grad(set_to_none=True)
        u = prior.adjust(x[ids], z[ids], theta)
        da = width(a[ids].unsqueeze(-2), u, kind)
        err = target[ids].unsqueeze(-2) + delta[ids].unsqueeze(-2) * da
        loss = torch.einsum("hspmt,p->m", err.square(), torch.from_numpy(old.W)) / (
            64 * 2 * 64
        )
        loss.sum().backward()
        assert theta.grad.isfinite().all()
        adam.step()
        losses.append(loss.detach().numpy())
    w = theta.detach().numpy()
    assert np.isfinite(w).all() and (np.abs(w).max((1, 2)) > 0).all()
    return w, {"theta": w.tolist(), "loss": np.stack(losses).tolist()}


def predict(row, w, kind):
    ((x, z, _, _), payload), a, delta = row
    original = payload[0]
    theta = np.concatenate([w, w[:1]])
    u = prior.adjust(*(torch.from_numpy(v) for v in (x, z, theta)))
    r = a[..., None, :]
    da = width(torch.from_numpy(r), u, kind).numpy()
    v = u.numpy()
    alt = np.where(v >= 0, v * (1 - r), v * r)
    if kind != "all":
        alt = np.where(
            ((r == 0) | (r == 1)) & (kind == "endpoints"), alt, v * r * (1 - r)
        )
    np.testing.assert_allclose(da, alt, atol=1e-14, rtol=0)
    assert (r + da).min() >= -1e-14 and (r + da).max() <= 1 + 1e-14
    pred = original + da * delta[..., None, :]
    np.testing.assert_array_equal(pred[:, :, :, -1], original[:, :, :, -1])
    assert pred.min() >= -1e-11 and pred.max() <= 1 + 1e-11
    return pred


def evaluate(row, preds):
    original, b, y, masks, steps, flips = row[0][1]
    values = np.stack([original, *preds], axis=-2)
    checks = []
    for t in range(2):
        v = values[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    raw = (b - y[:, None]) ** 2
    gain = (
        raw[:, None, :, None, None, :] - (values - y[:, None, None, None, None, :]) ** 2
    )
    score = np.einsum("hspmkt,p->smkht", gain, old.W)
    return np.einsum("smkht,lht->smklh", score, masks), masks.sum(-1), checks


def summarize(scores, ref):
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
                before = ref["rows"][key]
                by_trial = a / size[:, None, None]
                np.testing.assert_allclose(
                    by_trial[:, :, :2], before["byTrial"], rtol=0, atol=1e-13
                )
                for j, k in enumerate(MODELS):
                    for m, method in enumerate(("original", "learned")):
                        assert (
                            abs(mean[j, m] - before["means"][k + "/" + method]) < 1e-13
                        )
                results[key] = {
                    "means": {
                        k: dict(zip(VARIANTS, m.tolist(), strict=True))
                        for k, m in zip(MODELS, mean, strict=True)
                    },
                    "byTrial": by_trial.tolist(),
                }
    return results


def report(lock):
    path = ROOT / "rtm-autoresearch-2938-agreement-fit.json"
    assert fit.model.sha(path) == lock
    source = json.loads(path.read_text())
    data = load()
    scores = []
    fits = {}
    for i, n in enumerate(TRIALS):
        w, meta = prior.train([row[0] for row in data], i)
        assert n not in meta["trained"]
        for key in ("trained", "theta", "loss"):
            np.testing.assert_array_equal(meta[key], source["folds"][str(n)][key])
        info = {"trained": meta["trained"]}
        preds = [predict(data[i], w, "bounded")]
        for kind in VARIANTS[2:]:
            w, info[kind] = train(data, i, kind)
            preds.append(predict(data[i], w, kind))
        a, b, info["checks"] = evaluate(data[i], preds)
        fits[str(n)] = info
        scores.append((a, b))
        print("held", n, file=sys.stderr, flush=True)
    return {
        "run": 2950,
        "source": lock,
        "trials": TRIALS,
        "seed": prior.SEED,
        "models": MODELS,
        "variants": VARIANTS,
        "folds": fits,
        "rows": summarize(scores, source),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
