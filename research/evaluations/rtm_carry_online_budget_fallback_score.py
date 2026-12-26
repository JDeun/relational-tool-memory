"""R3794-3808. Can a learned fallback to the original prediction protect changed rules?"""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_fallback as training
import rtm_carry_online_budget_two_rates_score as previous
import torch

train = training.dual
score = previous.score
PATH = train.train.ROOT / "rtm-autoresearch-3776-two-rates-score.json"
LOCK = "fd17662e983e9f905f16013b654ff31bbbc12acba26da7df2197495fc740a14f"
SEEDS = tuple(range(380801, 380807))
NAMES = (*train.NAMES, "F", "first", "R3776")
IDS = [1, 5, 9, 6, 11]


def load(check):
    assert previous.sha(PATH) == LOCK
    ref = json.loads(PATH.read_text())
    _, features, original, old_hashes = previous.load(False)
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
    return ref, features, original, rates, hashes


def effects(features, panel, original, rates, i, t):
    old, e1 = previous.effects(features, panel, original, i, t)
    ab = score.study.cross_predictions(i)[0]
    f = ab + 0.8 * (panel[2] - ab)
    # Reuse the same time masks and independently checked squared-loss reduction.
    with patch.object(score.study, "cross_predictions", return_value=panel[1][None]):
        new, e2 = previous.effects(features, (*panel[:2], f, *panel[3:]), rates, i, t)
    g = np.concatenate([new[:9], old[5:6], np.zeros_like(old[:1]), old[:1]])
    return g, max(e1, e2)


def report(check):
    ref, features, original, rates, hashes = load(check)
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
            g, error = effects(features, panel, original, rates, i, t)
            gains.append(g.mean(-1))
            audit.append(error)
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, (j + 1) * 128)
                values = (g[:, sl] * weights[t, sl, :, None]).sum(2)
                for part, mask in meta[2].items():
                    k = f"{env}/{schedule}/{part}"
                    row = values[:, mask[sl]].mean(-1)
                    audit.extend(abs(row[[9, 11]] - np.array(refrows[k])[[5, 0]]))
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
        assert full.shape == (4, 12) and guards.shape == (20, 12)
        avg = full.mean(0)
        losses = (guards < 0).sum(0)
        protected = (
            [float(rows[f"shifted/{s}/change"][0]) for s in score.factor.seal.SCHEDULES]
            if n == 3456
            else []
        )
        ok = (
            avg[0] > max(avg[1:])
            and losses[0] <= losses[-1]
            and all(x >= 0 for x in protected)
        )
        counts = (full[:, :1] > full).sum(0)
        wins += int(counts[-1])
        hold += int(counts[6])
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
    assert len(set(labels)) == 60 and matrix.shape == (20000, 60) and max(audit) < 2e-15
    critical, lo = score.study.joint.simultaneous.simultaneous(point, matrix)
    if check:
        assert not hold
        print("R3776 replay and both endpoints", max(audit))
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
        "run": 3808,
        "registration": "541749c8",
        "source": LOCK,
        "weights": hashes,
        "seeds": SEEDS,
        "draws": 20000,
        "trials": trials,
        "names": NAMES,
        "wins": wins,
        "vsOnlyNow": hold,
        "critical": critical,
        "positive": None if lo is None else int((lo > 0).sum()),
        "contrasts": contrasts,
        "maxError": float(max(audit)),
        "pass": wins >= 8 and all(r["pass"] for r in trials.values()),
    }
    print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    report(p.parse_args().check)
