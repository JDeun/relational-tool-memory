"""R2821–2824. Does evidence against expiry justify re-use of the correction?"""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_withhold_evidence as data
import rtm_carry_online_current_pool_withhold_release as old
import torch

fit, score, study = old.fit, old.score, old.study
READ = old.READ
SOURCE = "6a0771ecc376fcf0dceb928f9276892fa5bc1d02344b60fe136fe0992988d3a6"
REGULAR = ("Arrival", "Free", "Held", "Reverse")
W = fit.train.W[None, :, None]


def load(path, lock, expected, source):
    assert data.model.sha(path) == lock
    with np.load(path) as f:
        assert tuple(f["columns"]) == data.COLUMNS and str(f["source"]) == source
        c = f["checks"]
        assert c.shape == (4,) and max(c[0], c[1]) < 1e-11 and c[2] > 0 and c[3] < 1e-10
        v = f["evidence"]
    assert v.shape == (*expected.shape, 4)
    p, q, h, w = np.moveaxis(v, -1, 0)
    assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-11
    np.testing.assert_allclose(h, w * p + (1 - w) * q, atol=1e-11, rtol=0)
    np.testing.assert_allclose(p, np.where(w > 0, expected, 0.0), atol=1e-11, rtol=0)
    return v


def release(a, valid, allow):
    assert a.shape == valid.shape == allow.shape
    peak = np.zeros_like(a[..., 0])
    out = a.copy()
    for t in range(a.shape[-1]):
        peak = np.where(allow[..., t], 0.0, peak)
        peak = np.where(valid[..., t], np.maximum(peak, a[..., t]), peak)
        out[..., t] = np.where(valid[..., t], peak, a[..., t])
    return out


def decisions(v, steps, active):
    observed = (steps[:, :, None] == np.arange(active.shape[-1])).any(1)[:, None, :]
    p, q, h, w = np.moveaxis(v, -1, 0)
    np.testing.assert_array_equal(w > 0, observed & active)
    plus = p < h - 1e-12
    minus = p > h + 1e-12
    assert (p[plus] < q[plus]).all() and (p[minus] > q[minus]).all()
    return plus, minus, observed


def prediction(a, b, f):
    return np.where(a == 1, b, f + a * (b - f))


def material(replay, ctx, stop, weights, stats, pooled, evidence):
    _, methods, common, _ = weights
    idx = (*np.indices(stop.shape), stop)
    columns, _, active, b, f = study.policy.baseline.prev.inputs(replay, ctx, stop)
    _, x, _ = fit.prior.features(columns, b, f, stats[idx], pooled[idx])
    valid = active & (abs(f - b) > 1e-12)
    plus, minus, observed = decisions(evidence[idx], ctx[1], active)
    actions = {}
    for k in READ:
        v, t = methods[k]
        a = fit.strength(*(torch.from_numpy(u) for u in (v[idx], t, common, x))).numpy()
        actions[k] = a
    return b, f, valid, active, plus, minus, observed, actions


def compare(args, ctx, ref):
    b, f, valid, active, plus, minus, observed, actions = args
    preds = {"full": f, "none": b}
    diagnostics = {}
    for k, a in actions.items():
        free = a
        held = old.old.irreversible(a, valid)
        arrival = old.release(a, valid, ctx[1])
        yes = release(a, valid, plus)
        reverse = release(a, valid, minus)
        for v in (yes, reverse):
            assert (arrival <= v).all() and (v <= held).all()
        for label, p in zip(
            ("", *REGULAR), (yes, arrival, free, held, reverse), strict=True
        ):
            out = prediction(p, b, f)
            np.testing.assert_array_equal(out[~active], b[~active])
            preds[k + label] = out
        diagnostics[k] = {}
        for suffix in REGULAR:
            d = abs(preds[k] - preds[k + suffix])
            diagnostics[k][suffix] = [
                float(np.average(z, weights=W * valid)) for z in (d > 1e-12, d)
            ]
    count, err = score.trial.prefix.audit(
        np.stack([*preds.values(), plus, minus], -1), ctx[1], ctx[2]
    )
    assert count > 0 and err < 1e-10
    loss, masks = score.trial.review.previous.risks(np.stack(list(preds.values())))
    risk = dict(zip(preds, loss, strict=True))
    diffs = {}
    check = {}
    for k in READ:
        assert abs(risk[k + "Free"].mean() - ref["brier"][k]) < 1e-13
        for label in REGULAR:
            diffs[k + "Vs" + label] = risk[k + label] - risk[k]
        for label in ("Free", "Held"):
            check[k + "Vs" + label] = risk[k + label] - risk[k + "Arrival"]
    for k in ("relationOff", "direct", "full", "none"):
        diffs["vs_" + k] = risk[k] - risk["internal"]
        tag = k if k in ("full", "none") else k + "Arrival"
        check["vs_" + tag.replace("Arrival", "Limited")] = (
            risk[tag] - risk["internalArrival"]
        )
    protected = {p: float(diffs["vs_none"][masks[p]].mean()) for p in score.PROTECT}
    frequencies = {
        k: float((mask * W).sum())
        for k, mask in (
            ("eligible", observed & active),
            ("supports", plus),
            ("opposes", minus),
        )
    }
    return (
        diffs,
        check,
        masks,
        {
            "releases": frequencies,
            "methods": diagnostics,
            "protected": protected,
            "prefixes": count,
            "error": err,
        },
    )


def inputs(replay, lock):
    base = study.policy.reference("2816-release", SOURCE)
    prior = study.policy.reference("2812-resume", base["source"])
    ref = study.policy.reference("2808-withhold", prior["source"])
    weights = study.verify(ref["train"])
    stats, pooled = fit.prior.paths.load("dev", fit.DEV)
    evidence = load(data.PATH, lock, stats[..., 0, 2], fit.DEV)
    ctx = study.policy.old.score.test.prepare(replay)
    return base, ref, ctx, (weights, stats, pooled, evidence)


def report(replay, lock):
    base, ref, ctx, common = inputs(replay, lock)
    early = ctx[4]["internal"]
    rows, draws, profiles = {}, [], {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        args = material(replay, ctx, stop, *common)
        diffs, check, masks, profiles[name] = compare(args, ctx, ref["profiles"][name])
        for phase in score.TARGET:
            assert len(check) == 10
            for k, v in check.items():
                assert (
                    abs(
                        v[masks[phase]].mean()
                        - base["rows"][f"{name}/{k}/{phase}"]["mean"]
                    )
                    < 1e-13
                )
            for k, v in diffs.items():
                r, d = study.policy.gate.cal.study.contrast(v, masks[phase], ctx[-1])
                rows[f"{name}/{k}/{phase}"] = r
                draws.append(d)
    assert len(rows) == len(draws) == 64 and all(len(d) == 20000 for d in draws)
    critical = old.crossed.intervals(rows, draws)
    return {
        "run": 2824,
        "source": SOURCE,
        "evidence": lock,
        "profiles": profiles,
        "rows": rows,
        "critical": critical,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
