"""R5351. Measure tool success predictions after sharing duration priors across pairs."""

import json

import numpy as np
import rtm_carry_online_budget_duration_hedge as hedge
import torch

REG = "2b91098cc6b7781be7c0b5078505af0a6d4747e7"
LOCK = "21050c4b15bd40dc2a7f1e8248930b2bc9cd910591a74532783e688bffbb3d95"
stream = hedge.stream
direct = stream.direct
risk, f, prior = direct.risk, direct.f, direct.prior
NAMES = (*hedge.NAMES, "F", "odds", "first")


def allocation(errors):
    if errors.shape[-1] % 2 or not np.isfinite(errors).all():
        raise ValueError("Unpaired observations")
    a, b = errors[..., ::2], errors[..., 1::2]
    w = 0.5 * (1 + np.sign(a - b))
    return np.stack([w, 1 - w], -1).reshape(errors.shape)


def priors(r):
    if r.shape[-1] % 2:
        raise ValueError("Unpaired histories")
    return np.repeat(hedge.predict(r)[1][..., ::2], 2, axis=-1)


def posterior(p, r):
    if not (((p >= 0) & (p <= 1)).all() and np.isfinite(r).all()):
        raise ValueError("Invalid duration inputs")
    with np.errstate(divide="ignore"):
        a = np.log(p) + r
        return np.exp(a - np.logaddexp(a, np.log1p(-p)))


def evaluate(i, t, doc, obs, data, ratio, y, masks, old):
    x = ratio[0, ..., -1].reshape(2, 8, 32, 9)
    seed = (5336 + i) * 100 + 1
    order, b = stream.paths(seed)
    h = order + 32 * np.arange(8)[:, None, None]
    np.testing.assert_array_equal(
        np.sort(h, axis=2), np.broadcast_to(np.arange(256).reshape(8, 1, 32), h.shape)
    )
    series = ratio[0, t, h, b, 63]
    np.testing.assert_array_equal(series, stream.sequences(x, seed)[t])
    _, _, scores = hedge.predict(series)
    expected = np.array(old["blocks"])[:, i, :, t].reshape(8, 7)
    np.testing.assert_allclose(
        scores[..., 1:].mean((-2, -1)).T, expected, atol=1e-10, rtol=0
    )
    p = priors(series)
    for j in range(0, 32, 2):
        changed = series.copy()
        changed[..., j : j + 2] *= -1
        np.testing.assert_array_equal(
            priors(changed)[..., j : j + 2], p[..., j : j + 2]
        )
    w = allocation(doc["error"][t, h, b])
    np.testing.assert_array_equal(w[..., 0::2] + w[..., 1::2], 1.0)
    assert (w.sum(-1) == 16).all()
    refs = direct.predict(data, t, obs)
    saved = np.broadcast_to(doc["one"][t], (3, 256, 9, 64)).copy()
    saved[(slice(None), *obs[0])] = refs[4:7]
    sums = np.empty((8, 6, len(NAMES)))
    counts = np.empty((8, 6))
    error = 0.0
    for k in range(8):
        hk, bk = h[k].ravel(), b[k].ravel()
        mass = w[k].ravel()
        live = np.arange(64) >= doc["steps"][hk, 5, None] + 2
        fixed, odds, first = saved[:, hk, bk]
        long, short = data[0][:, 1, t][:, hk, bk]
        q = posterior(p[:, k].reshape(7, -1, 1), ratio[1, t, hk, bk])
        preds = np.where(live, long + q * (short - long), first)
        mix = data[2][1, t, hk, bk]
        error = max(error, float(abs(preds[2] - np.where(live, mix, first)).max()))
        all_methods = np.concatenate((preds, np.stack([fixed, odds, first])))
        assert (
            np.isfinite(all_methods).all()
            and all_methods.min() >= 0
            and all_methods.max() <= 1
        )
        actual = y[hk]
        gain = (first - actual) ** 2 - (all_methods - actual) ** 2
        assert not gain[:, ~live].any()
        mask = np.stack([masks[n][hk] for n in direct.WINDOWS]) * mass[None, :, None]
        counts[k] = mask.sum((1, 2))
        sums[k] = mask.reshape(6, -1) @ gain.reshape(len(NAMES), -1).T
    assert error < 1e-10 and (counts[:, 0] == stream.REPEATS * 16 * 64).all()
    return sums, counts, error


def report(path=f.ROOT / "rtm-autoresearch-5350-duration-hedge.json"):
    assert f.pred.sha(path) == LOCK
    old = json.loads(path.read_text())["test"]
    src = risk.load(False)
    assert src[-1] == direct.reference()["test"]
    sums = np.empty((4, 2, 8, 6, len(NAMES)))
    counts = np.empty(sums.shape[:-1])
    hashes = []
    error = 0.0
    for i, t, _, doc, (y, masks), _, obs in risk.panels(False, src):
        if t == 0:
            data = direct.panel(5336 + i, direct.evidence.ROOT)
            hashes.append(data[-1])
            with np.load(direct.evidence.path(5336 + i)) as z:
                ratio = z["logRatio"]
        sums[i, t], counts[i, t], err = evaluate(
            i, t, doc, obs, data, ratio, y, masks, old
        )
        error = max(error, err)
    assert len(hashes) == 4 and np.isfinite(sums).all()
    blocks = (
        (sums[:, :, :, 0] / counts[:, :, :, 0, None])
        .reshape(4, 2, 2, 4, len(NAMES))
        .transpose(2, 0, 3, 1, 4)
    )
    avg, se, ok, c = prior.simultaneous(blocks[..., :1] - blocks[..., 1:])
    assert avg.size == 36
    gains, results = {}, {}
    losses = []
    for e, env in enumerate(risk.ENVS):
        for t, name in enumerate(f.SCHEDULES):
            key = env + "/" + name
            sl = slice(e * 4, e * 4 + 4)
            n = counts[:, t, sl].sum((0, 1))
            assert (n > 0).all()
            v = sums[:, t, sl].sum((0, 1)) / n[:, None]
            np.testing.assert_allclose(
                v[0], blocks[e, :, :, t].mean((0, 1)), atol=1e-12, rtol=0
            )
            gains[key] = v.tolist()
            losses.extend(
                key + "/" + m
                for m, row in zip(direct.WINDOWS[1:], v[1:], strict=True)
                if row[0] < -1e-12
            )
            row = {}
            for j, m in enumerate(NAMES[1:]):
                ix = e, t, j
                a, d = avg[ix], c * se[ix]
                row[m] = [
                    float(a),
                    float(a - d) if ok[ix] else None,
                    float(a + d) if ok[ix] else None,
                ]
            results[key] = row
    wins = int((ok & (avg > c * se)).sum())
    return {
        "run": 5351,
        "registration": REG,
        "source": LOCK,
        "test": src[-1],
        "hashes": hashes,
        "exploratory": True,
        "methods": NAMES,
        "windows": direct.WINDOWS,
        "repeats": stream.REPEATS,
        "seeds": prior.partial.SEEDS,
        "draws": prior.partial.DRAWS,
        "blocks": blocks.tolist(),
        "counts": counts.tolist(),
        "sums": sums.tolist(),
        "gains": gains,
        "results": results,
        "error": error,
        "critical": c,
        "wins": wins,
        "losses": losses,
        "pass": wins == 36 and not losses,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
