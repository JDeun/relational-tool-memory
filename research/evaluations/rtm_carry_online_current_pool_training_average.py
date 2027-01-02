"""R2750. Replace the four learned interaction features by training-only means."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_training_reads as source
import torch

prev = source.prev
policy = source.policy
score = prev.score
LABELS = source.LABELS
MAIN = ("relationOff", "global", "time", "response", "direct", "full")


def averages(scores, bits, w):
    # Average the four features *after* tanh, as consumed by the gate.
    assert scores.shape[:-1] == bits.shape and np.isin(bits, [0, 1]).all()
    assert len(w) == bits.shape[1] and min(w) >= 0 and abs(w.sum() - 1) < 1e-12
    a = np.tanh(scores)
    by_time = np.average(a, axis=1, weights=w).mean(0)
    overall = by_time.mean(0)
    by_response = []
    mass = []
    for r in (0, 1):
        weights = (bits == r) * w[None, :, None]
        total = weights.sum((0, 1))
        mean = np.divide(
            (weights[..., None] * a).sum((0, 1)),
            total[:, None],
            out=by_time.copy(),
            where=total[:, None] > 0,
        )
        by_response.append(mean)
        mass.append(total)
    table = np.stack(by_response)
    mass = np.stack(mass)
    np.testing.assert_allclose(
        (table * mass[..., None]).sum(0) / len(bits), by_time, atol=1e-12, rtol=0
    )
    return overall, by_time, table, mass


def methods(lock):
    assert source.model.sha(source.PATH) == lock
    with np.load(source.PATH) as f:
        np.testing.assert_array_equal(f["writes"], source.weights())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert (
            str(f["source"]) == source.train.old.SOURCE
            and abs(f["checks"]).max() < 1e-8
        )
        readouts = f["scores"]
    train = source.inputs()[..., 1, 3]
    with np.load(source.train.data.PATH) as d:
        bits = d["test_x"][..., 1, 3]
    assert bits.shape == (384, 9, 4) and np.isin(bits, [0, 1]).all()
    neutral = prev.verify(source.NEUTRAL)["neutral"]
    raw, theta = policy.verify(prev.fit.CONTROL)
    main = {
        k: (raw[k], theta["internal" if k == "relationOff" else k])
        for k in ("internal", "direct", "relationOff")
    }
    methods = {"main": main, "neutral": {k: neutral[k] for k in main}}
    summary = {}
    for name, s in zip(LABELS, readouts, strict=True):
        row = methods[name]
        x, t = row["internal"]
        global_mean, time_mean, conditional, mass = averages(s, train, source.train.W)
        summary[name] = {
            "mean": global_mean.tolist(),
            "time": time_mean.tolist(),
            "conditional": conditional.tolist(),
            "mass": mass.tolist(),
        }
        for key, value in (
            ("global", global_mean),
            ("time", time_mean),
            ("response", conditional[bits.astype(int), np.arange(4)]),
        ):
            # Reuse the audited prediction routine. Its first operation is tanh.
            h = np.broadcast_to(value, x.shape)
            r = np.arctanh(h.clip(-np.nextafter(1.0, 0.0), np.nextafter(1.0, 0.0)))
            np.testing.assert_allclose(np.tanh(r), h, atol=1e-14, rtol=0)
            row[key] = (r, t)
    return methods, summary


def report(replay, lock):
    data, summary = methods(lock)
    regimes = prev.fit.previous.reg.load(prev.fit.previous.SOURCE, True)
    ctx = policy.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = prev.forecasts(replay, ctx, stop, regimes, data)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        protected = {}
        for label in LABELS:
            candidate = label + "/internal"
            protected[label] = {
                k: score.trial.compare(
                    risk["none"] - risk[candidate], masks[k], ctx[-1]
                )
                for k in score.PROTECT
            }
            for key in MAIN:
                other = key if key == "full" else label + "/" + key
                same = np.array_equal(pred[candidate], pred[other])
                for phase in score.TARGET:
                    r, draw = prev.gate.cal.study.contrast(
                        risk[other] - risk[candidate], masks[phase], ctx[-1]
                    )
                    tag = f"{label}/{name}/{key}/{phase}"
                    rows[tag] = {**r, "identical": same}
                    samples[tag] = draw
        profiles[name] = {"audit": audit, "protected": protected, "brier": brier}
    assert len(rows) == 48 and len(ctx[-1]) == 20000
    critical = prev.gate.cal.bounds(rows, samples)
    return {
        "run": 2750,
        "source": lock,
        "summary": summary,
        "profiles": profiles,
        "rows": rows,
        "critical": critical,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
