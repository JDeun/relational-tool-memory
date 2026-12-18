"""R3553–3560. Restrict the same frozen trust reader to one posterior component."""

import json

import numpy as np
import rtm_carry_online_budget_factor_score as study
import torch

prior = study.prior
factor = study.factor
ROUTES = ("whole", "cause", "within")
NAMES = prior.reader.METHODS[:6]
SEEDS = tuple(range(356001, 356007))
SOURCE = factor.ROOT / "rtm-autoresearch-3552-factor-score.json"


def evaluate(panel, cross, t):
    _, a, b, _, y, step, first, last, _ = panel
    p, q = a[t], b[t]
    error = p - y[:, None]
    mask = np.arange(64) >= step[:, None, None]
    gains = []
    for start in (p, *cross[:, t]):
        base = start - y[:, None]
        delta = q - start
        gain = np.zeros((6, *p.shape))
        for keep, rates in ((~mask, first), (mask, last)):
            x = rates[:, :, t]
            gain += keep * (
                error**2
                - base**2
                - 2 * base * delta * x.mean(0)[..., None]
                - delta**2 * (x * x).mean(0)[..., None]
            )
        direct = np.zeros_like(gain)
        for before, after in zip(first[:, :, t], last[:, :, t], strict=True):
            alpha = np.where(mask, after[..., None], before[..., None])
            direct += error**2 - (start * (1 - alpha) + alpha * q - y[:, None]) ** 2
        np.testing.assert_allclose(gain, direct / len(first), atol=1e-15, rtol=0)
        gains.append(gain)
    return np.stack(gains)


def compare(err, w, gain, row):
    effects = np.stack(
        [gain[1:, 0] - v for v in (gain[0, 0], gain[1:, 1], gain[1:, 5])], 1
    )
    ref = np.stack([row[1:, 0] - v for v in (row[0, 0], row[1:, 1], row[1:, 5])], 1)
    flat = effects.mean(-1).reshape(6, 128, 9)
    blocks = []
    for h in range(0, 128, 32):
        s = slice(h, h + 32)
        a = study.joint.group(err[s], flat[:, s], w[s]).T
        np.testing.assert_allclose(
            a, prior.audit.pairs(err[s], flat[:, s]), atol=1e-15, rtol=0
        )
        blocks.append(a)
    x = np.concatenate(blocks)
    np.testing.assert_allclose(x.mean(0), ref.ravel(), atol=1e-15, rtol=0)
    return x


def report():
    ref = json.loads(SOURCE.read_text())
    assert tuple(ref["methods"]) == study.METHODS
    history = prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(prior.reader.PATH) as f:
        err = np.concatenate([history, f["grid"][None, ..., 5, 0]])
    passgate = np.ones(2, bool)
    wins = np.zeros(2, int)
    trials = {}
    estimates = []
    samples = []
    labels = []
    errors = []
    for r, (panel, meta) in enumerate(
        zip(prior.panels(), study.old.metadata(), strict=True)
    ):
        n, _, _, w, *_ = panel
        assert n == factor.RUNS[r] == meta[0]
        benchmark = ref["trials"][str(n)]
        assert benchmark["source"] == factor.seal.sha(factor.output(r))
        cross = study.cross_predictions(r)
        rows = {}
        outputs = [evaluate(panel, cross, t) for t in range(2)]
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * j + 128)
            columns = []
            for t, s in enumerate(factor.seal.SCHEDULES):
                tag = f"{env}/{s}"
                gain = outputs[t][:, :, sl]
                val = (gain * w[t, sl, :, None]).sum(3)
                for part, mask in meta[2].items():
                    key = f"{tag}/{part}"
                    row = val[:, :, mask[sl]].mean(-1)
                    rows[key] = row
                    errors.extend(abs(row[0] - [panel[-1][key][k] for k in NAMES]))
                columns.append(
                    compare(err[r, t, sl], w[t, sl], gain, rows[tag + "/all"])
                )
                labels.extend(
                    f"{n}/{tag}/{route}/{k}"
                    for route in ROUTES[1:]
                    for k in ("whole", "direct", "relationOff")
                )
            mat = np.column_stack(columns)
            counts = np.random.default_rng(SEEDS[2 * r + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            estimates.extend(mat.mean(0))
            samples.append(counts.reshape(20000, 128) @ mat / 128)

        full, guard = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, 3, 6) and guard.shape == (20, 3, 6)
        avg = full.mean(0)
        losses = (guard < 0).sum(0)
        better = (full[:, 1:, 0] > full[:, :1, 0]).sum(0)
        wins += better
        passgate &= avg[1:, 0] > np.max(avg[1:, 1:], axis=1)
        passgate &= avg[1:, 0] > avg[0, 0]
        passgate &= avg[1:, 0] > np.array(benchmark["mean"])[1:3]
        passgate &= avg[1:, 0] > benchmark["mean"][0]
        passgate &= losses[1:, 0] <= losses[0, 0]
        omitted = None
        if n == 3456:
            omitted = np.mean(
                [
                    np.einsum("rmhpt,hp->rm", g, study.old.reweight(err[r, t], w[t]))
                    / (256 * 64)
                    for t, g in enumerate(outputs)
                ],
                axis=0,
            )
            passgate &= omitted[1:, 0] > omitted[0, 0]
            omitted = omitted.tolist()
        trials[n] = {
            "mean": avg.tolist(),
            "wins": better.tolist(),
            "omitted": omitted,
            "losses": losses.tolist(),
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    assert len(errors) == 432 and max(errors) < 1e-15
    draws = np.column_stack(samples)
    assert draws.shape == (20000, 72) and len(set(labels)) == 72
    points = np.asarray(estimates)
    critical, low = study.joint.simultaneous.simultaneous(points, draws)
    assert low is not None
    se = draws.std(0, ddof=1)
    contrasts = {
        k: {"mean": float(points[i]), "lower": float(low[i]), "se": float(se[i])}
        for i, k in enumerate(labels)
    }
    return {
        "run": 3560,
        "routes": ROUTES,
        "methods": NAMES,
        "source": factor.seal.sha(SOURCE),
        "trials": trials,
        "seeds": SEEDS,
        "draws": 20000,
        "critical": critical,
        "contrasts": contrasts,
        "positive": int((low > 0).sum()),
        "pass": (passgate & (wins >= 8)).tolist(),
        "wins": wins.tolist(),
        "maxError": float(max(errors)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
