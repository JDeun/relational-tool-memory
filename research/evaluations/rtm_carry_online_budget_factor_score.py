"""R3545–3552. Attribute paired Brier gains across two orders of posterior updates."""

import json

import numpy as np
import rtm_carry_online_budget_factor as factor
import torch

old = factor.alignment.old
prior = old.prior
joint = factor.seal.joint
METHODS = ("full", "within", "cause", "causeShare", "withinShare", "internal")
TESTS = ("within-full", "cause-full", "causeShare", "withinShare")
SEEDS = tuple(range(355201, 355207))


def gains(panel, cross, t):
    _, a, b, _, y, step, first, last, _ = panel
    p, q = a[t], b[t]
    obs = y[:, None]
    values = np.stack([q, *cross[:, t]])
    raw = (p - obs) ** 2 - (values - obs) ** 2
    delta = values - p
    np.testing.assert_allclose(raw, (2 * (obs - p) - delta) * delta, atol=1e-15, rtol=0)
    full, within, cause = raw
    cause_share = (cause + full - within) / 2
    within_share = (within + full - cause) / 2
    np.testing.assert_allclose(cause_share + within_share, full, atol=1e-15, rtol=0)
    use = np.arange(64) >= step[:, None, None]
    alpha = np.where(use, last[:, 0, t, ..., None], first[:, 0, t, ..., None])
    internal = (p - obs) ** 2 - ((p - obs + alpha * (q - p)) ** 2).mean(0)
    return np.stack([*raw, cause_share, within_share, internal])


def jackknife(e, w, gain, reference):
    diff = np.concatenate([gain[1:3] - gain[0], gain[3:5]]).mean(-1)
    blocks = []
    for i in range(0, 128, 32):
        sl = slice(i, i + 32)
        block = joint.group(e[sl], diff[:, sl], w[sl]).T
        other = prior.audit.pairs(e[sl], diff[:, sl])
        np.testing.assert_allclose(other, block, atol=1e-15, rtol=0)
        blocks.append(block)
    x = np.concatenate(blocks)
    ref = np.r_[reference[1:3] - reference[0], reference[3:5]]
    np.testing.assert_allclose(x.mean(0), ref, atol=1e-15, rtol=0)
    return x


def cross_predictions(r):
    path = factor.output(r)
    with np.load(path) as f:
        assert int(f["trial"]) == factor.RUNS[r] and float(f["error"]) < 1e-10
        assert str(f["source"]) == factor.alignment.SOURCES[r][1]
        assert str(f["predictions"]) == factor.LOCKS[r]
        cross = f["cross"]
    assert (
        cross.shape == (2, 2, 256, 9, 64)
        and cross.min() >= 0
        and cross.max() <= 1 + 1e-12
    )
    # R3270 stores no pre-reply forecasts, while R3449 retains the full history.
    num, lock = factor.alignment.SOURCES[r]
    data = factor.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert factor.seal.sha(data) == lock
    with np.load(data) as d:
        before = np.arange(64) < d["steps"][:, 5, None, None] + 2
    if r == 0:
        one = factor.panel.inputs()[-1]
    else:
        src = (factor.seal.previous.frozen.PATH, factor.seal.frozen.PATH)[r - 1]
        assert factor.seal.sha(src) == factor.LOCKS[r]
        with np.load(src) as f:
            one = f["one"]
    assert not np.where(before, cross - one, 0).any()
    return np.where(before, 0.0, cross) if r < 2 else cross


def report():
    history = prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(prior.reader.PATH) as f:
        err = np.concatenate([history, f["grid"][None, ..., 5, 0]])
    assert err.shape == (3, 2, 256, 9)
    labels = []
    samples = []
    estimates = []
    trials = {}
    errors = []
    passed = np.ones(2, bool)
    wins = np.zeros(2, int)
    for r, (panel, meta) in enumerate(zip(prior.panels(), old.metadata(), strict=True)):
        n, p, _, w, *_ = panel
        assert n == meta[0] == factor.RUNS[r]
        cross = cross_predictions(r)
        with np.load(
            factor.ROOT
            / f"rtm-autoresearch-{factor.alignment.SOURCES[r][0]}-pool-inputs.npz"
        ) as d:
            before = np.arange(64) < d["steps"][:, 5, None, None] + 2
        assert not np.where(before, cross - p, 0).any()
        effects = [gains(panel, cross, t) for t in range(2)]
        rows = {}
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * j + 128)
            columns = []
            for t, s in enumerate(factor.seal.SCHEDULES):
                g = effects[t][:, sl]
                value = (g * w[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    key = f"{env}/{s}/{part}"
                    row = value[:, mask[sl]].mean(1)
                    ref = panel[-1][key]
                    errors.extend(abs(row[[0, 5]] - [ref["full"], ref["internal"]]))
                    rows[key] = row
                tag = f"{env}/{s}/all"
                columns.append(jackknife(err[r, t, sl], w[t, sl], g, rows[tag]))
                labels.extend(f"{n}/{env}/{s}/{k}" for k in TESTS)
            x = np.column_stack(columns)
            counts = np.random.default_rng(SEEDS[2 * r + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            estimates.extend(x.mean(0))
            samples.append(counts.reshape(20000, 128) @ x / 128)
        full, guard = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, 6) and guard.shape == (20, 6)
        avg = full.mean(0)
        losses = (guard < 0).sum(0)
        better = (full[:, 1:3] > full[:, :1]).sum(0)
        wins += better
        passed &= (avg[1:3] > max(avg[0], avg[5])) & (losses[1:3] <= losses[0])
        omitted = None
        if n == 3456:
            omitted = np.mean(
                [
                    np.einsum("mhpt,hp->m", g, old.reweight(err[r, t], w[t]))
                    / (256 * 64)
                    for t, g in enumerate(effects)
                ],
                axis=0,
            )
            passed &= omitted[1:3] > omitted[0]
            omitted = omitted.tolist()
        trials[n] = {
            "source": factor.seal.sha(factor.output(r)),
            "mean": avg.tolist(),
            "losses": losses.tolist(),
            "wins": better.tolist(),
            "omitted": omitted,
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    assert len(errors) == 144 and max(errors) < 1e-15
    draws = np.column_stack(samples)
    points = np.array(estimates)
    assert draws.shape == (20000, 48) and len(set(labels)) == 48
    critical, lo = joint.simultaneous.simultaneous(points, draws)
    assert lo is not None
    se = draws.std(0, ddof=1)
    contrasts = {
        k: {"mean": float(points[i]), "lower": float(lo[i]), "se": float(se[i])}
        for i, k in enumerate(labels)
    }
    return {
        "run": 3552,
        "methods": METHODS,
        "trials": trials,
        "wins": wins.tolist(),
        "pass": (passed & (wins >= 8)).tolist(),
        "seeds": SEEDS,
        "draws": 20000,
        "contrasts": contrasts,
        "critical": critical,
        "positive": int((lo > 0).sum()),
        "maxError": float(max(errors)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
