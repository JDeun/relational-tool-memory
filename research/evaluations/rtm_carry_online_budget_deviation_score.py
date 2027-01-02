"""R3687-3700. Compare the deviation write with prior and matched controls."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_component_score as score
import rtm_carry_online_budget_deviation as train
import torch

PRIOR = train.ROOT / "rtm-autoresearch-3608-component-score.json"
LOCK = "36f8dbcde8d7de8f8453850e0bb4ee4eadd22bd4760c5451dc7b3c7baa1bb821"
SEEDS = tuple(range(370001, 370007))
LABELS = ("direct", "relationOff", "hidden", "calibrated", "R3608")
sha = train.base.model.sha


def capture():
    effects = {}
    original = score.policy

    def record(panel, cross, t, rates, grid, calibration):
        n, _, _, w, *_ = panel
        raw = original(panel, cross, t, rates, grid, calibration)
        assert (n, t) not in effects
        effects[n, t] = (raw.mean(-1), w[t])
        return raw

    with patch.object(score, "policy", record):
        r = score.report()
    assert len(effects) == 6
    return r, effects


def previous():
    assert sha(PRIOR) == LOCK
    r, effects = capture()
    assert json.loads(json.dumps(r, allow_nan=False)) == json.loads(PRIOR.read_text())
    return r, effects


def evaluate(old, past, r, current, check=False):
    early = score.prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(score.prior.reader.PATH) as f:
        errors = np.concatenate([early, f["grid"][None, ..., 5, 0]])
    labels, points, samples = [], [], []
    wins = 0
    passed = r["pass"]
    trials = {}
    audit = []
    for i, n in enumerate(score.factor.RUNS):
        base, trial = old["trials"][n], r["trials"][n]
        count = 0
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * (j + 1))
            cols = []
            for t, s in enumerate(score.factor.seal.SCHEDULES):
                tag = f"{env}/{s}/all"
                prev, w = past[n, t]
                gain, v = current[n, t]
                np.testing.assert_array_equal(w, v)
                d = gain[:1] - np.concatenate([gain[[1, 5, 6, 7]], prev[:1]])
                paired = []
                for h in range(sl.start, sl.stop, 32):
                    block = slice(h, h + 32)
                    err = errors[i, t, block]
                    vals = d[:, block]
                    rows = score.study.joint.group(err, vals, w[block]).T
                    np.testing.assert_allclose(
                        rows, score.prior.audit.pairs(err, vals), atol=1e-14, rtol=0
                    )
                    paired.append(rows)
                x = np.concatenate(paired)
                a = np.array(trial["rows"][tag])
                b = base["rows"][tag][0]
                expected = a[0] - np.r_[a[[1, 5, 6, 7]], b]
                audit.append(float(abs(x.mean(0) - expected).max()))
                count += int(a[0] > b)
                labels.extend(f"{n}/{env}/{s}/{k}" for k in LABELS)
                cols.append(x)
            values = np.column_stack(cols)
            ns = np.random.default_rng(SEEDS[2 * i + j]).multinomial(
                32, [1 / 32] * 32, (20000, 4)
            )
            points.extend(values.mean(0))
            samples.append(
                sum(ns[:, k] @ block for k, block in enumerate(np.split(values, 4)))
                / 128
            )
        threshold = max(base["mean"])
        ok = (
            trial["pass"]
            and trial["mean"][0] > threshold
            and trial["losses"][0] <= base["losses"][0]
        )
        if n == 3456:
            ok = ok and trial["omitted"][0] > base["omitted"][0]
        trials[n] = {
            **trial,
            "oldThreshold": threshold,
            "vs3608": count,
            "pass": bool(ok),
        }
        passed = passed and ok
        wins += count
    assert len(audit) == 12 and max(audit) < 1e-15 and len(set(labels)) == 60
    draws = np.column_stack(samples)
    assert draws.shape == (20000, 60)
    mu = np.asarray(points)
    sd = draws.std(0, ddof=1)
    critical, lo = score.study.joint.simultaneous.simultaneous(mu, draws)
    if check:
        assert not wins and not draws[:, 4::5].any() and lo is None
    elif lo is not None:
        z = np.percentile(np.max((draws - mu) / sd, axis=1), 95)
        np.testing.assert_allclose(lo, mu - z * sd, atol=1e-15, rtol=0)
    contrasts = {}
    for i, k in enumerate(labels):
        if not k.endswith("/R3608"):
            ref = r["contrasts"][k]
            assert abs(mu[i] - ref["mean"]) < 1e-15
            if not check:
                assert abs(sd[i] - ref["se"]) < 1e-15
        contrasts[k] = {
            "mean": float(mu[i]),
            "se": float(sd[i]),
            "lower": None if lo is None else float(lo[i]),
        }
    return {
        **r,
        "run": 3700,
        "registration": "bd3a77e8",
        "previous": LOCK,
        "input": sha(train.PATH),
        "seeds": SEEDS,
        "critical": critical,
        "positive": None if lo is None else int((lo > 0).sum()),
        "vs3608": wins,
        "pass": bool(passed and wins >= 8),
        "trials": trials,
        "contrasts": contrasts,
        "pairedError": max(audit),
    }


def report():
    old, past = previous()
    with train.centered(), patch.object(score, "SEEDS", SEEDS):
        r, current = capture()
    for seed in train.SEEDS:
        with np.load(train.output(seed)) as f:
            assert f["neutral"].max() < 1e-8
            for k in ("internal", "direct", "mixed"):
                init = train.base.model.policy.policy.initial(k).numpy()
                np.testing.assert_array_equal(f["w_" + k][1, 0], init[1, 0])
    return evaluate(old, past, r, current)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        old, past = previous()
        print("R3608 paired error", evaluate(old, past, old, past, True)["pairedError"])
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
