"""R2475–2477. Compare fixed and per-request revisions on the development panel."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_revise as train
import torch

old = train.old
trial = old.trial
PROTECT = ("change", "fault", "returnedRule", "returnedFault", "novel")
TARGET = ("all", "returnedRule")
FIT = "7a0ccf92b51fcfec3a0ab3f07eccb9d539059da05f43c727e301a6269fb2580a"
CANDIDATE = "live_internal"
MAIN = (
    "fixed_internal",
    "live_direct",
    "live_mlp",
    "live_linearized",
    "live_mixed",
    "live_relationOff",
    "prior",
    "full",
)


def predict(x, raw, dynamic, theta, active, b, f):
    a = (1 + train.design(x, raw, dynamic) @ theta).clip(0, 1)
    alpha = np.where(active, a, 0.0)
    pred = b + alpha * (f - b)
    assert np.isfinite(pred).all()
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    return alpha, pred


def decide(gains, protected):
    return all(gains[k][m]["bounds"][0] > 0 for k in MAIN for m in TARGET) and all(
        protected[k]["mean"] >= 0 for k in PROTECT
    )


def evaluate(replay, ctx, stop, weights, ref):
    b, q = replay[:2]
    idx = (*np.indices(stop.shape), stop)
    with np.load(train.data.PATH) as d, np.load(train.parent.fit.PATH) as p:
        j = d["test_j"][idx]
        wrong = d["test_x"][idx][..., 1, 3]
        prior = p["alpha"][train.READ.index("internal")][idx]
        raw = {k: s[idx] for k, s in zip(train.READ, p["scores"], strict=True)}
    np.testing.assert_array_equal((ctx[2] >> j) & 1, wrong)
    f, when = old.prior.memory.apply(b, q, ctx[1], stop, j)
    x, recovered, active = train.features(b, f, when, stop, wrong)
    np.testing.assert_array_equal(recovered, f)
    forecasts = {"none": b, "full": f, "prior": b + prior[..., None] * (f - b)}
    audit = {}
    for name, theta in weights.items():
        tag, k = name.split("_")
        a, pred = predict(x, raw[k], tag == "live", np.asarray(theta), active, b, f)
        np.testing.assert_array_equal(pred[~active], b[~active])
        count, err = trial.prefix.audit(np.stack([a, pred], -1), ctx[1], ctx[2])
        assert count > 0 and err < 1e-10
        forecasts[name] = pred
        matter = abs(f - b) > 1e-12
        count_weight = np.einsum("hpt,p->", matter, train.W)

        def portion(condition, m=matter, den=count_weight):
            return float(np.einsum("hpt,p->", m * condition, train.W) / den)

        audit[name] = {
            "prefixes": count,
            "maxError": err,
            "mean": portion(a),
            "ignore": portion(a <= 1e-12),
            "full": portion(a >= 1 - 1e-12),
        }
    loss, masks = trial.review.previous.risks(np.stack(list(forecasts.values())))
    risk = dict(zip(forecasts, loss, strict=True))
    brier = {k: float(v.mean()) for k, v in risk.items()}
    for k in ("none", "full", "prior"):
        np.testing.assert_allclose(
            brier[k], ref["internal" if k == "prior" else k], atol=1e-13, rtol=0
        )

    def delta(k, m):
        return trial.compare(risk[k] - risk[CANDIDATE], masks[m], ctx[-1])

    gains = {k: {m: delta(k, m) for m in TARGET} for k in risk if k != CANDIDATE}
    protected = {m: delta("none", m) for m in PROTECT}
    return {
        "audit": audit,
        "brier": brier,
        "gains": gains,
        "protected": protected,
        "pass": decide(gains, protected),
    }


def report(replay):
    assert train.model.sha(train.PATH) == FIT
    assert train.model.sha(train.parent.fit.PATH) == train.PAIRS
    assert train.model.sha(train.data.PATH) == old.SOURCE
    path = train.PATH.with_name("rtm-autoresearch-2444-centered.json")
    assert train.model.sha(path) == train.REF
    ref = json.loads(path.read_text())
    ctx = old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    weights = json.loads(train.PATH.read_text())["weights"]
    assert set(weights) == {
        tag + "_" + k for tag in ("live", "fixed") for k in train.READ
    }
    profiles = {
        k: evaluate(replay, ctx, stop, weights, ref["profiles"][k]["brier"])
        for k, stop in (("alarm", early), ("fourth", np.full_like(early, 3)))
    }
    return {
        "run": 2477,
        "train": FIT,
        "reference": train.REF,
        "profiles": profiles,
        "draws": len(ctx[-1]),
        "pass": all(v["pass"] for v in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(trial.prior.replay())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
