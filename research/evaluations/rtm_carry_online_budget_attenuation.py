"""R3497–3504. Apply only fault or change probabilities available at review time."""

import json

import numpy as np
import rtm_carry_online_budget_impact as impact
import torch

prior = impact.prior.prior
seal = impact.seal
IDS = (*prior.IDS, 8)
METHODS = (*prior.NAMES, "full")
RULES = ("original", "fault", "change")


def metadata():
    data = prior.cause.fit.prev.load()
    old = prior.cause.study.masses()[-2:]
    for r, n in enumerate((3086, 3246)):
        mask = dict(zip(prior.cause.data.PHASES, data["masks"][5 + r], strict=True))
        yield n, old[r], mask
    items, key, _ = seal.load()
    observed = [
        impact.trial.decode(
            item, seal.panel.b.fresh.read(seal.target(item["version"])), key
        )
        for item in items
    ]
    y, phase = map(np.concatenate, zip(*observed, strict=True))
    with np.load(prior.reader.PATH) as f:
        yield 3456, f["rows"][..., 1, 5:], impact.trial.masks(y, phase, items)


def reweight(err, w):
    i = impact.INDEX
    keep = np.arange(i // 32 * 32, i // 32 * 32 + 32)
    keep = keep[keep != i]
    e = err[keep]
    mass = seal.joint.data.a.W
    d = e[:, None, :, None] - e[None, :, None, :]
    win = 0.5 * (np.sign(d) + 1)
    win[np.arange(31), np.arange(31)] = 0
    out = w.copy()
    out[i] = 0
    out[keep] = (win @ mass).sum(1) * mass / 30 * (32 / 31)
    assert abs(out.sum() - 128) < 1e-12
    return out


def evaluate(one, two, y, first, last, steps, prob):
    c, f, _ = np.moveaxis(prob, -1, 0)
    assert np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1
    scales = np.stack([np.ones_like(f), 1 - f, 1 - c])
    delta = two - one
    target = y[:, None]
    later = np.arange(64) >= steps[:, None, None]
    raw = np.zeros((3, 5, *delta.shape))
    for phase, rates in ((~later, first), (later, last)):
        selected = rates[:, prior.IDS]
        all_rates = np.concatenate([selected, np.ones_like(selected[:, :1])], 1)
        a = all_rates[:, None] * scales[None, :, None]
        b = 2 * delta * (target - one)
        raw += (a.mean(0)[..., None] * b - (a**2).mean(0)[..., None] * delta**2) * phase
        # Check a full history from every cohort by direct prediction for all arms.
        for h in range(0, 256, 32):
            sl = slice(h, h + 32)
            mixed = one[sl] + a[..., sl, :, None] * delta[sl]
            check = ((one[sl] - target[sl]) ** 2 - (mixed - target[sl]) ** 2).mean(0)
            np.testing.assert_allclose(
                raw[..., sl, :, :] * phase[sl], check * phase[sl], atol=1e-15, rtol=0
            )
    return raw


def report():
    trials = {}
    errors = []
    wins = 0
    passed = True
    for panel, meta in zip(prior.panels(), metadata(), strict=True):
        n, p, q, w, y, step, first, last, reference = panel
        label, cause, masks = meta
        assert n == label and cause.shape == (2, 256, 9, 3)
        np.testing.assert_array_equal(cause[0], cause[1])
        rows = {}
        omit = []
        for t, s in enumerate(seal.SCHEDULES):
            raw = evaluate(p[t], q[t], y, first[:, :, t], last[:, :, t], step, cause[t])
            values = np.einsum("rmhpt,hp->rmht", raw, w[t])
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * (j + 1))
                for part, flag in masks.items():
                    tag = f"{env}/{s}/{part}"
                    row = values[:, :, sl][:, :, flag[sl]].mean(-1)
                    errors.extend(abs(row[0] - [reference[tag][k] for k in METHODS]))
                    rows[tag] = row
            if n == 3456:
                with np.load(prior.reader.PATH) as z:
                    err = z["grid"][t, ..., 5, 0]
                weight = reweight(err, w[t])
                omit.append(np.einsum("rmhpt,hp->rm", raw, weight) / (256 * 64))
        overall = np.stack([v for k, v in rows.items() if k.endswith("/all")])
        guard = np.stack([v for k, v in rows.items() if not k.endswith("/all")])
        assert overall.shape == (4, 3, 5) and guard.shape == (20, 3, 5)
        avg = overall.mean(0)
        harms = (guard < 0).sum(0)
        better = int((overall[:, 1, 0] > overall[:, 0, 0]).sum())
        wins += better
        passed = passed and bool(
            avg[1, 0] > max(avg[0, 0], avg[2, 0], avg[1, 1])
            and harms[1, 0] <= harms[0, 0]
        )
        trials[n] = {
            "mean": avg.tolist(),
            "losses": harms.tolist(),
            "wins": better,
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
        if omit:
            no = np.mean(omit, 0)
            trials[n]["omitted"] = no.tolist()
            passed = passed and bool(no[1, 0] > no[0, 0])
            smaller = bool(no[1, 0] - no[0, 0] < avg[1, 0] - avg[0, 0])
    assert len(errors) == 360 and max(errors) < 1e-15
    return {
        "run": 3504,
        "trial": prior.PRIOR,
        "methods": METHODS,
        "rules": RULES,
        "trials": trials,
        "wins": wins,
        "pass": passed,
        "forecast": [wins >= 7, smaller],
        "maxError": float(max(errors)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
