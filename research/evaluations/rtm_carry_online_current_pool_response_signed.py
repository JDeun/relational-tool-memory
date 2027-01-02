"""R2956–2962. Learn signed agreement utility before projecting the decision."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_reconsider as prev
import torch

NAMES = (*prev.MODELS, "evidence")
STATES = ("noRead", "bounded", "endpoints", "all", "ridge")
OFF = prev.MODELS.index("relationOff")


def signals(n, row):
    ((_, z, _, _), _), _, delta = row
    _, stops, pair, _, _, _ = prev.read.load(n)
    h, p = np.indices((256, 9))
    e = np.stack([pair[h, p, stop][..., 0, 1, 4] for stop in stops], 1)
    assert e.shape == delta.shape[:-1] and abs(e).max() <= 1 + 1e-12
    raw = np.stack([np.ones_like(e), e, abs(e), e**2], -1)
    # Evidence is never used for prediction until the post-verification observation.
    return np.concatenate([z, raw[..., None, :]], -2)


def moments(x, z, delta, residual, w):
    # Restrict fitting to the rows where the gradient can be nonzero.
    h, s, p, t = np.nonzero(delta)
    u = delta[h, s, p, t] * np.sqrt(w[p])
    dx = x[h, s, p, t] * u[:, None]
    y = -residual[h, s, p, t] * np.sqrt(w[p])
    moments = []
    for i in range(z.shape[-2]):
        phi = (z[h, s, p, i, :, None] * dx[:, None, :]).reshape(len(t), 80)
        moments.append((phi.T @ phi, phi.T @ y))
    return tuple(np.stack(v) for v in zip(*moments, strict=True))


def solve(g, r):
    assert g.shape == (80, 80) and r.shape == (80,)
    rho = np.trace(g) / 80
    if rho == 0:
        assert not g.any() and not r.any()
        return np.zeros((4, 20)), 0.0, 0.0
    assert rho > 0 and np.isfinite(rho)
    matrix = g / rho + np.eye(80)
    rhs = r / rho
    q = np.linalg.solve(matrix, rhs)
    err = float(np.linalg.norm(matrix @ q - rhs) / max(1e-30, np.linalg.norm(rhs)))
    assert err < 1e-10 and np.isfinite(q).all()
    assert q @ matrix @ q - 2 * rhs @ q <= 1e-12
    return q.reshape(4, 20), float(rho), err


def fit(stats, held):
    train = [i for i in range(5) if i != held]
    assert len(train) == 4
    g, r = [np.sum(q, axis=0) for q in zip(*(stats[i] for i in train), strict=True)]
    solved = [solve(m, v) for m, v in zip(g, r, strict=True)]
    w, rho, errors = zip(*solved, strict=True)
    theta = np.stack(w)
    assert not theta[OFF].any()
    theta[OFF] = theta[0]
    return theta, {
        "trained": [prev.TRIALS[i] for i in train],
        "rho": rho,
        "errors": errors,
        "theta": theta.tolist(),
    }


def calculate(row, z, theta):
    ((x, _, _, _), payload), a, delta = row
    original = payload[0]
    before = np.concatenate([original, original[:, :, :, 1:2]], axis=3)
    raw = np.einsum("hspmi,mij->hspmj", z, theta)
    adjustment = np.einsum("hspmj,hsptj->hspmt", raw, x)
    proposal = a[..., None, :] + adjustment
    limited = proposal.clip(0, 1)
    out = before + delta[..., None, :] * (limited - a[..., None, :])
    np.testing.assert_array_equal(out[:, :, :, OFF], before[:, :, :, OFF])
    assert np.isfinite(out).all() and out.min() >= -1e-11 and out.max() <= 1 + 1e-11
    mask = delta[..., None, :] != 0
    np.testing.assert_array_equal(np.where(mask, before, out), before)
    clipped = mask & ((proposal < 0) | (proposal > 1))
    return before, out, clipped


def evaluate(n, row, z, w, source, parent):
    theta = [np.array(v["theta"]) for v in (parent, source["endpoints"], source["all"])]
    other = [
        prev.predict(row, v, k) for v, k in zip(theta, prev.VARIANTS[1:], strict=True)
    ]
    before, after, clipped = calculate(row, z, w)
    # The evidence control uses direct's original error path, with no historical learned variant.
    prev_preds = np.stack(
        [np.concatenate([v, before[:, :, :, 6:]], 3) for v in other], 4
    )
    preds = np.concatenate([before[..., None, :], prev_preds, after[..., None, :]], 4)
    _, b, y, masks, steps, flips = row[0][1]
    checks = []
    for t in range(2):
        v = preds[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    raw = (b - y[:, None]) ** 2
    gain = (
        raw[:, None, :, None, None, :] - (preds - y[:, None, None, None, None, :]) ** 2
    )
    w_path = prev.old.W
    score = np.einsum("hspmkt,p->smkht", gain, w_path)
    clip = np.einsum("hspmt,p->smht", clipped, w_path)
    valid = np.einsum("hspt,p->sht", row[2] != 0, w_path)
    return (
        np.einsum("smkht,lht->smklh", score, masks),
        masks.sum(-1),
        np.einsum("smht,lht->smlh", clip, masks),
        np.einsum("sht,lht->slh", valid, masks),
    ), checks


def summarize(scores, source):
    num, den, clip, live = (np.stack(v) for v in zip(*scores, strict=True))
    results = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(prev.old.cohorts.SCHEDULES):
            for r, phase in enumerate(prev.bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                count = den[:, r, sl].sum(-1)
                a = num[:, t, :, :, r, sl].sum(-1)
                assert count.min() > 0
                mean = a.sum(0) / count.sum()
                by_trial = a / count[:, None, None]
                np.testing.assert_allclose(
                    by_trial[:, :6, :4],
                    source["rows"][key]["byTrial"],
                    atol=1e-13,
                    rtol=0,
                )
                active = live[:, t, r, sl].sum()
                clipped = clip[:, t, :, r, sl].sum((0, -1))
                assert (clipped <= active + 1e-12).all()
                values = {}
                for j, k in enumerate(NAMES):
                    values[k] = {
                        s: float(v)
                        for s, v in zip(STATES, mean[j], strict=True)
                        if k != "evidence" or s in ("noRead", "ridge")
                    }
                    values[k]["clipped"] = (
                        float(clipped[j] / active) if active > 0 else None
                    )
                results[key] = {
                    "means": values,
                    "active": float(active / count.sum()),
                    "ridgeByTrial": by_trial[:, :, -1].tolist(),
                }
    return results


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-2950-reconsider.json"
    assert prev.fit.model.sha(path) == lock
    source = json.loads(path.read_text())
    parent = prev.ROOT / "rtm-autoresearch-2938-agreement-fit.json"
    assert prev.fit.model.sha(parent) == source["source"]
    ref = json.loads(parent.read_text())
    data = prev.load()
    stats = []
    signals_by_trial = []
    for n, row in zip(prev.TRIALS, data, strict=True):
        z = signals(n, row)
        signals_by_trial.append(z)
        ((x, _, _, residual), _), _, delta = row
        stats.append(moments(x, z, delta, residual, prev.old.W))
        print("moments", n, file=sys.stderr, flush=True)
    scores = []
    fits = {}
    for i, n in enumerate(prev.TRIALS):
        theta, meta = fit(stats, i)
        assert n not in meta["trained"]
        r, meta["checks"] = evaluate(
            n,
            data[i],
            signals_by_trial[i],
            theta,
            source["folds"][str(n)],
            ref["folds"][str(n)],
        )
        fits[str(n)] = meta
        scores.append(r)
        print("held", n, file=sys.stderr, flush=True)
    return {
        "run": 2962,
        "source": lock,
        "models": NAMES,
        "trials": prev.TRIALS,
        "fits": fits,
        "rows": summarize(scores, source),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
