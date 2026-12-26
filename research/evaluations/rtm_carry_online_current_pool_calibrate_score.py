"""R2664–2666. Compare training-calibrated propagation on development histories."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_calibrate_fit as fit
import rtm_carry_online_current_pool_propagate_score as prev
import torch

score = prev.score
study = prev.prev.gate.cf.study
REF = "2dea84aa911a7ff7305ccffb2829ce95bd2a02e2a39c81656815cc15c6c16349"
MAIN = (
    *fit.prev.NAMES[1:],
    "relationOff",
    "original",
    "originalDirect",
    "local",
    "channel",
    "full",
    "trace_mlp",
)


def blend(anchor, pred, rate):
    assert 0 <= rate <= 1
    if rate == 0:
        return anchor
    if rate == 1:
        return pred
    return np.where(pred == anchor, anchor, anchor + rate * (pred - anchor))


def adjust(pred, rates):
    out = {k: v for k, v in pred.items() if k not in ("fixed", "fixedDirect")}
    out.update(original=pred["internal"], originalDirect=pred["direct"])
    for k, t in {**rates, "relationOff": rates["internal"]}.items():
        out[k] = blend(pred["constant"], pred[k], t)
    assert set(out) == {"internal", "none", *MAIN} and len(MAIN) == 15
    return out


def bounds(rows, samples):
    active = [k for k, r in rows.items() if not r["identical"]]
    for r in rows.values():
        r["lower"] = 0.0 if r["identical"] else None
    if not active:
        return None
    critical, lower = study.simultaneous(
        np.array([rows[k]["mean"] for k in active]),
        np.column_stack([samples[k] for k in active]),
    )
    if lower is not None:
        for k, v in zip(active, lower, strict=True):
            rows[k]["lower"] = float(v)
    return critical


def report(replay, lock):
    rates = fit.load(lock)
    path = fit.PATH.with_name("rtm-autoresearch-2635-propagate.json")
    assert fit.prev.data.model.sha(path) == REF
    ref = json.loads(path.read_text())
    ctx, _, data = prev.material(replay, fit.HEADS)
    early = ctx[4]["internal"]
    rows = {}
    samples = {}
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        raw, _ = prev.forecasts(replay, ctx, stop, data)
        pred = adjust(raw, rates)
        n, err = score.trial.prefix.audit(
            np.stack(list(pred.values()), -1), ctx[1], ctx[2]
        )
        assert n > 0 and err < 1e-10
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in (
            "none",
            "full",
            "local",
            "channel",
            "trace_mlp",
            "constant",
            "original",
            "originalDirect",
        ):
            key = {"original": "internal", "originalDirect": "direct"}.get(k, k)
            np.testing.assert_allclose(
                brier[k], ref["profiles"][name]["brier"][key], atol=1e-13, rtol=0
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {
            "audit": {"prefixes": n, "error": err},
            "protected": protected,
            "brier": brier,
        }
        for key in MAIN:
            identical = np.array_equal(pred[key], pred["internal"])
            for phase in score.TARGET:
                r, draw = study.contrast(
                    risk[key] - risk["internal"], masks[phase], ctx[-1]
                )
                if identical:
                    assert r["mean"] == 0 and not np.any(draw)
                tag = f"{name}/{key}/{phase}"
                rows[tag] = {**r, "identical": identical}
                samples[tag] = draw
    assert len(ctx[-1]) == 20000
    critical = bounds(rows, samples)
    return {
        "run": 2666,
        "train": lock,
        "reference": REF,
        "rates": rates,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": prev.prev.earlier.qualified(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
