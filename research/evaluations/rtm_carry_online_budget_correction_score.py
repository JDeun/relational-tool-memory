"""R3887-3904. Can internal writes improve a cross-fitted external trust rule?"""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_correction as training
import rtm_carry_online_budget_direction_fit as direct
import rtm_carry_online_budget_direction_reader_score as prior
import rtm_carry_online_budget_two_rates_score as previous
import torch

train = training.dual
score = previous.score
PATH = direct.joint.ROOT / "rtm-autoresearch-3856-direction-reader-score.json"
LOCK = "9eab8be80815c5150f82032d4af4c36a6f9fee620d9fdfe97f60b64856871ea7"
TABLE = training.cross.SOURCE
TABLE_LOCK = training.cross.LOCK
SEEDS = tuple(range(390401, 390407))
NAMES = (*prior.NAMES[:11], "R3856", "R3880")
IDS = [1, 5, 11, 8]


def signed(r):
    # Reconstruct tanh(x) from sigmoid(log(4)+2*x) and check against raw logits.
    return (5 * r - 4) / (4 - 3 * r)


def load(check):
    assert previous.sha(PATH) == LOCK and previous.sha(TABLE) == TABLE_LOCK
    ref = json.loads(PATH.read_text())
    _, features, _, original, old_hashes = prior.load(False)
    assert old_hashes == ref["weights"]
    if check:
        rates = np.ones_like(original)
        rates[:, 1] = 0
        rates[:, 5] = 0.8
        hashes = []
    else:
        with (
            patch.object(train, "output", training.output),
            patch.object(train, "prepare", training.prepare),
        ):
            _, current, rates, hashes = previous.load(False)
        assert set(current) == set(features)
        for k in current:
            np.testing.assert_array_equal(current[k], features[k])
        for i, seed in enumerate(train.train.SEEDS):
            with np.load(training.output(seed)) as z:
                np.testing.assert_allclose(
                    signed(rates[i, :6]), np.tanh(z["scores"]), atol=4e-15, rtol=0
                )
    return ref, features, original, rates, hashes


def effects(features, panel, original, rates, i, t, table):
    n, p, q, w, y, v, *_ = panel
    ab = score.study.cross_predictions(i)[0]
    f = ab + 0.8 * (q - ab)
    num, lock = score.factor.alignment.SOURCES[i]
    source = direct.joint.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert previous.sha(source) == lock
    with np.load(source) as z:
        u = z["steps"][:, 5] + 2
    keys, delta, residual, _, h, k = direct.observations(
        p[t], q[t], ab[t], w[t], y, u, v
    )
    hh, r, kk = np.where((f[t] != p[t]) & (w[t, :, :, None] > 0))
    np.testing.assert_array_equal(h, hh)
    np.testing.assert_array_equal(k, kk)
    stages = [score.stages(features, rates[..., j], n) for j in range(2)]
    late = (v[h] > u[h]) & (k >= v[h])

    def selected(pair):
        early, last = pair
        return np.where(late, last[:, :, t][:, :, h, r], early[:, :, t][:, :, h, r])

    old = [score.stages(features, original[..., j], n) for j in range(2)]
    prior_beta = np.where(delta > 0, selected(old[0])[:, 0], selected(old[1])[:, 0])
    s = signed(np.where(delta > 0, selected(stages[0]), selected(stages[1])))
    base = table[keys[4]]
    beta = base + s * np.where(s < 0, base, 1 - base)
    assert (beta >= 0).all() and (beta <= 1).all()
    np.testing.assert_array_equal(beta[:, 5], np.broadcast_to(base, beta[:, 5].shape))
    second = (1 - abs(s)) * base + np.maximum(s, 0)
    e1 = float(abs(second - beta).max())
    gain = 2 * residual * delta * beta.mean(0) - delta**2 * (beta**2).mean(0)
    actual = (residual**2 - (residual - delta * beta) ** 2).mean(0)
    e2 = float(abs(actual - gain).max())
    assert e2 < 2e-15
    g = np.zeros((13, *p[t].shape))
    g[:9, h, r, k] = gain[:9]
    g[9, h, r, k] = residual**2 - (residual - delta) ** 2
    g[11, h, r, k] = (residual**2 - (residual - delta * prior_beta) ** 2).mean(0)
    g[12, h, r, k] = residual**2 - (residual - table[keys[4]] * delta) ** 2
    e3 = float(abs(g[5] - g[12]).max())
    return g, max(e1, e2, e3)


def report(check):
    ref, features, original, rates, hashes = load(check)
    external = json.loads(TABLE.read_text())
    table = np.array(external["development"]["direction"]["beta"])
    old = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errs = np.concatenate([old, f["grid"][None, ..., 5, 0]])
    trials = {}
    audit = []
    samples = []
    mu = []
    labels = []
    wins = 0
    hold = 0
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0] == score.factor.RUNS[i]
        weights = panel[3]
        rows = {}
        refrows = ref["trials"][str(n)]["rows"]
        gains = []
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            g, error = effects(features, panel, original, rates, i, t, table)
            gains.append(g.mean(-1))
            audit.append(error)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, (j + 1) * 128)
                values = (g[:, sl] * weights[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    k = f"{env}/{schedule}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    audit.extend(abs(row[[9, 11]] - np.array(refrows[k])[[9, 0]]))
                    audit.append(abs(row[12] - external["rows"][f"{n}/{k}"][4] * 1e-6))
                    if check:
                        np.testing.assert_allclose(
                            row[[0, 2, 3, 4, 6, 7, 8]], row[9], atol=1e-15, rtol=0
                        )
                        np.testing.assert_allclose(row[[1, 10]], 0, atol=1e-15, rtol=0)
                    rows[k] = row
        for j, env in enumerate(("usual", "shifted")):
            cols = []
            for t, schedule in enumerate(score.factor.seal.SCHEDULES):
                blocks = []
                k = f"{env}/{schedule}/all"
                diff = gains[t][:1] - gains[t][IDS]
                for h in range(128 * j, 128 * (j + 1), 32):
                    sl = slice(h, h + 32)
                    e = errs[i, t, sl]
                    x = score.study.joint.group(e, diff[:, sl], weights[t, sl]).T
                    np.testing.assert_allclose(
                        x, score.prior.audit.pairs(e, diff[:, sl]), rtol=0, atol=1e-14
                    )
                    blocks.append(x)
                b = np.concatenate(blocks)
                audit.append(abs(b.mean(0) - (rows[k][0] - rows[k][IDS])).max())
                cols.append(b)
                labels.extend(f"{n}/{env}/{schedule}/{NAMES[m]}" for m in IDS)
            paired = np.column_stack(cols)
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            mu.extend(paired.mean(0))
            samples.append(ns.reshape(20000, 128) @ paired / 128)
        full, guards = [
            np.stack([v for k, v in rows.items() if k.endswith("/all") == flag])
            for flag in (True, False)
        ]
        assert full.shape == (4, 13) and guards.shape == (20, 13)
        avg = full.mean(0)
        losses = (guards < 0).sum(0)
        protected = (
            [float(rows[f"shifted/{s}/change"][0]) for s in score.factor.seal.SCHEDULES]
            if n == 3456
            else []
        )
        ok = (
            avg[0] > max(avg[1:])
            and avg[0] * 1e6 >= external["developmentTargets"][i]
            and losses[0] <= losses[12]
            and all(x >= 0 for x in protected)
        )
        counts = (full[:, :1] > full).sum(0)
        wins += int(counts[12])
        hold += int(counts[1])
        trials[n] = {
            "mean": avg.tolist(),
            "losses": losses.tolist(),
            "wins": counts.tolist(),
            "protected": protected,
            "pass": bool(ok),
            "rows": {k: v.tolist() for k, v in rows.items()},
        }
    matrix = np.column_stack(samples)
    point = np.array(mu)
    assert len(set(labels)) == 48 and matrix.shape == (20000, 48) and max(audit) < 2e-15
    critical, lo = score.study.joint.simultaneous.simultaneous(point, matrix)
    if check:
        assert max(audit) < 2e-15
        print("R3856 and R3880 replay and both endpoints", max(audit))
        return
    se = matrix.std(0, ddof=1)
    if lo is not None:
        z = np.percentile(np.max((matrix - point) / se, axis=1), 95)
        np.testing.assert_allclose(lo, point - z * se, atol=1e-15, rtol=0)
    contrasts = {
        k: {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lo is None else float(lo[i]),
        }
        for i, k in enumerate(labels)
    }
    doc = {
        "run": 3904,
        "registration": "39b3e61a",
        "crossFit": training.LOCK,
        "directionTable": TABLE_LOCK,
        "source": LOCK,
        "weights": hashes,
        "seeds": SEEDS,
        "draws": 20000,
        "trials": trials,
        "names": NAMES,
        "wins": wins,
        "vsDirect": hold,
        "critical": critical,
        "positive": None if lo is None else int((lo > 0).sum()),
        "contrasts": contrasts,
        "maxError": float(max(audit)),
        "pass": wins >= 8 and hold >= 8 and all(r["pass"] for r in trials.values()),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
