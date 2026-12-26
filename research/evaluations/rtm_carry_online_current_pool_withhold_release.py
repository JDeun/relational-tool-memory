"""R2813–2816. Require a new observation before relaxing prior withholding."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_crossed as crossed
import rtm_carry_online_current_pool_withhold_resume as old
import rtm_carry_online_current_pool_withhold_score as study
import torch

fit = study.fit
score = study.score
READ = ("internal", "relationOff", "direct")


def release(a, valid, steps):
    observed = (steps[:, :, None] == np.arange(a.shape[-1])).any(axis=1)
    peak = np.zeros_like(a[..., 0])
    out = a.copy()
    for t in range(a.shape[-1]):
        peak = np.where(observed[:, None, t], 0.0, peak)
        peak = np.where(valid[..., t], np.maximum(peak, a[..., t]), peak)
        out[..., t] = np.where(valid[..., t], peak, a[..., t])
    return out


def compare(replay, ctx, stop, weights, stats, pooled, ref):
    _, methods, common, _ = weights
    idx = (*np.indices(stop.shape), stop)
    columns, _, active, b, f = study.policy.baseline.prev.inputs(replay, ctx, stop)
    _, x, _ = fit.prior.features(columns, b, f, stats[idx], pooled[idx])
    valid = active & (abs(f - b) > 1e-12)
    weight = valid * fit.train.W[None, :, None]
    preds = {"full": f, "none": b}
    results = {}
    for k in READ:
        v, t = methods[k]
        a = fit.strength(*(torch.from_numpy(u) for u in (v[idx], t, common, x))).numpy()
        peak = old.irreversible(a, valid)
        limited = release(a, valid, ctx[1])
        assert (a <= limited).all() and (limited <= peak).all()
        assert (peak >= a).all() and not peak[~active].any()
        for label, q in ((k, a), (k + "Held", peak), (k + "Limited", limited)):
            preds[label] = np.where(q == 1, b, f + q * (b - f))
            np.testing.assert_array_equal(preds[label][~active], b[~active])
        diff = abs(preds[k] - preds[k + "Limited"])
        assert not diff[~valid].any()
        np.testing.assert_allclose(diff, (limited - a) * abs(b - f), atol=1e-13, rtol=0)
        results[k] = {
            "changedFraction": float(np.average(diff > 1e-12, weights=weight)),
            "meanAbsChange": float(np.average(diff, weights=weight)),
        }
    count, err = score.trial.prefix.audit(
        np.stack(list(preds.values()), -1), ctx[1], ctx[2]
    )
    assert count > 0 and err < 1e-10
    loss, masks = score.trial.review.previous.risks(np.stack(list(preds.values())))
    risk = dict(zip(preds, loss, strict=True))
    for k in READ:
        assert abs(risk[k].mean() - ref["brier"][k]) < 1e-13
    values = {}
    for k in READ:
        values[k + "VsFree"] = risk[k] - risk[k + "Limited"]
        values[k + "VsHeld"] = risk[k + "Held"] - risk[k + "Limited"]
    for k in ("relationOffLimited", "directLimited", "full", "none"):
        values["vs_" + k] = risk[k] - risk["internalLimited"]
    protected = {p: float(values["vs_none"][masks[p]].mean()) for p in score.PROTECT}
    return (
        values,
        masks,
        {"protected": protected, "methods": results, "prefixes": count, "error": err},
    )


def report(replay, lock):
    origin = study.policy.reference("2812-resume", lock)
    ref = study.policy.reference("2808-withhold", origin["source"])
    weights = study.verify(ref["train"])
    stats, pooled = fit.prior.paths.load("dev", fit.DEV)
    ctx = study.policy.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, draws, profiles = {}, [], {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        values, masks, profiles[name] = compare(
            replay, ctx, stop, weights, stats, pooled, ref["profiles"][name]
        )
        for phase in score.TARGET:
            for method in READ:
                restored = (values[method + "VsHeld"] - values[method + "VsFree"])[
                    masks[phase]
                ].mean()
                assert (
                    abs(restored - origin["rows"][f"{name}/{method}/{phase}"]["mean"])
                    < 1e-13
                )
            for k, v in values.items():
                r, d = study.policy.gate.cal.study.contrast(v, masks[phase], ctx[-1])
                rows[f"{name}/{k}/{phase}"] = r
                draws.append(d)
    assert len(rows) == len(draws) == 40 and all(len(d) == 20000 for d in draws)
    critical = crossed.intervals(rows, draws)
    return {
        "run": 2816,
        "source": lock,
        "profiles": profiles,
        "rows": rows,
        "critical": critical,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
