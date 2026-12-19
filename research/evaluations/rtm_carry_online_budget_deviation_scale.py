"""R3701-3712. Cross-trial scaling of the second write around its null rate."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_deviation_score as candidate
import torch

train = candidate.train
score = candidate.score
PATH = train.ROOT / "rtm-autoresearch-3700-deviation-score.json"
IDS = [0, 1, 2, 3, 4, 6]
NAMES = [score.NAMES[i] for i in IDS]


def value(coef, rate):
    return coef[..., 0] + rate * (coef[..., 1] - rate * coef[..., 2])


def best(coef):
    b, a = coef[..., 1], coef[..., 2]
    assert np.all(a >= 0)
    x = np.divide(b, 2 * a, out=np.zeros_like(a), where=a > 0).clip(0, 1)
    assert not b[a == 0].any()
    grad = b - 2 * a * x
    assert (grad * (1 - x) <= 1e-15).all() and (grad * x >= -1e-15).all()
    return x


def coefficients(panel, rates, ab, t):
    _, p, q, w, y, step, *_ = panel
    target = y[:, None]
    d = q[t] - ab
    start = ab + 0.8 * d
    baseline = (p[t] - target) ** 2
    first = baseline - (start - target) ** 2
    late = np.arange(64) >= step[:, None, None]
    sums = np.zeros((6, 3, 256, 9, 64))
    sums[:, 0] = first
    for stage, mask in zip(rates, (~late, late), strict=True):
        change = stage[:, IDS, t] - 0.8
        sums[:, 1] += 2 * (target - start) * d * mask * change.mean(0)[..., None]
        sums[:, 2] += d * d * mask * (change**2).mean(0)[..., None]
    coef = np.einsum("mkhpt,hp->mhtk", sums, w[t])
    del sums
    assert (coef[..., 2] >= 0).all()
    errors = []
    for scale in (0.0, 0.37, 1.0):
        direct = np.zeros((6, 256, 64))
        for f, g in zip(*rates, strict=True):
            a = np.where(late, g[IDS, t, ..., None], f[IDS, t, ..., None])
            ratio = (1 - scale) * 0.8 + scale * a
            forecast = (1 - ratio) * ab + ratio * q[t]
            direct += (
                np.einsum("mhpt,hp->mht", baseline - (target - forecast) ** 2, w[t]) / 5
            )
        errors.append(abs(direct - value(coef, scale)).max())
    assert max(errors) < 2e-15
    return coef, float(max(errors))


def reconstruct(data, values, report):
    tables = []
    errors = []
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        rates = score.stages(data, values, n)
        ab = score.study.cross_predictions(i)[0]
        rows = {}
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            coef, error = coefficients(panel, rates, ab[t], t)
            errors.append(error)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, j * 128 + 128)
                for part, flag in meta[2].items():
                    key = f"{env}/{s}/{part}"
                    row = coef[:, sl][:, flag[sl]].mean(1)
                    ref = np.array(report["trials"][str(n)]["rows"][key])
                    assert row.shape == (6, 3)
                    errors.extend(abs(value(row, 1) - ref[IDS]))
                    errors.extend(abs(value(row, 0) - ref[5]))
                    rows[key] = row
        assert len(rows) == 24
        tables.append(rows)
    assert max(errors) < 2e-15
    return tables, max(errors)


def summary(rows, flag):
    v = np.stack([z for key, z in rows.items() if key.endswith("/all") == flag])
    assert v.shape == ((4 if flag else 20), 6, 3)
    return v


def run(check):
    assert candidate.sha(candidate.PRIOR) == candidate.LOCK
    prior = json.loads(candidate.PRIOR.read_text())
    if check:
        report = prior
        inputs, values, hashes = score.predictions()
    else:
        report = json.loads(PATH.read_text())
        assert report["previous"] == candidate.LOCK and report[
            "input"
        ] == candidate.sha(train.PATH)
        with train.centered():
            inputs, values, hashes = score.predictions()
    assert hashes == report["weights"]
    tables, error = reconstruct(inputs, values, report)
    coef = np.stack([summary(table, True).mean(0) for table in tables])
    trials = {}
    for i, n in enumerate(score.factor.RUNS):
        fitting = [j for j in range(3) if j != i]
        fit = coef[fitting].sum(0)
        rate = best(fit)
        oracle = best(coef[i])
        upper = value(coef[i], oracle)
        gain = value(coef[i], rate)
        assert np.all(upper + 1e-15 >= gain)
        assert np.all(upper + 1e-15 >= value(coef[i], 1))
        base = prior["trials"][str(n)]
        raw = report["trials"][str(n)]["mean"]
        threshold = max(*gain[1:], raw[5], raw[0], *base["mean"])
        losses = (value(summary(tables[i], False), rate) < 0).sum(0)
        passed = gain[0] > threshold and losses[0] <= base["losses"][0]
        trials[n] = {
            "fit": [score.factor.RUNS[j] for j in fitting],
            "coef": coef[i].tolist(),
            "best": oracle.tolist(),
            "upper": upper.tolist(),
            "rate": rate.tolist(),
            "mean": gain.tolist(),
            "losses": losses.tolist(),
            "threshold": float(threshold),
            "pass": bool(passed),
            "rows": {k: value(v, rate).tolist() for k, v in tables[i].items()},
        }
    if check:
        print("R3608 curve error", error)
        return
    print(
        json.dumps(
            {
                "run": 3712,
                "registration": "a3f25809",
                "source": candidate.sha(PATH),
                "methods": NAMES,
                "trials": trials,
                "pass": all(r["pass"] for r in trials.values()),
                "maxError": float(error),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)
