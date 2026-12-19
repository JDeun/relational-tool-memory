"""R2485–2486. Test the registered 32 contrasts on development data only."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_traces as fit
import torch

study = fit.study
score = study.score
train = study.train
old = study.old
LOCK = "e76d6427dc41c3be28303e822fe08ac2dd8181d041bd1aeafd21e1fa878deafe"
MAIN = (
    *(f"trace_{k}" for k in train.READ if k != "internal"),
    "reset_internal",
    "live_internal",
    "full",
)
CANDIDATE = "trace_internal"


def inputs(replay, ctx, stop):
    b, q = replay[:2]
    idx = (*np.indices(stop.shape), stop)
    with np.load(train.data.PATH) as d, np.load(train.parent.fit.PATH) as p:
        j = d["test_j"][idx]
        wrong = d["test_x"][idx][..., 1, 3]
        raw = {k: s[idx] for k, s in zip(train.READ, p["scores"], strict=True)}
    np.testing.assert_array_equal((ctx[2] >> j) & 1, wrong)
    f, when = old.prior.memory.apply(b, q, ctx[1], stop, j)
    x, recovered, active = train.features(b, f, when, stop, wrong)
    np.testing.assert_array_equal(recovered, f)
    return x, raw, active, b, f


def forecasts(inputs, ctx, weights):
    x, raw, active, b, f = inputs
    results = {"none": b, "full": f}
    audit = {}
    dif = f - b
    designs = {
        "live": x,
        "trace": fit.features(x, dif, True),
        "reset": fit.features(x, dif, False),
    }
    for key, theta in weights.items():
        tag, k = key.split("_")
        a, p = score.predict(
            designs[tag], raw[k], True, np.asarray(theta), active, b, f
        )
        np.testing.assert_array_equal(p[~active], b[~active])
        count, err = score.trial.prefix.audit(np.stack([a, p], -1), ctx[1], ctx[2])
        assert count > 0 and err < 1e-10
        matter = abs(dif) > 1e-12
        avg = np.einsum("hpt,p->", a * matter, train.W) / np.einsum(
            "hpt,p->", matter, train.W
        )
        audit[key] = {"prefixes": count, "error": err, "mean": float(avg)}
        results[key] = p
    return results, audit


def material():
    ref_path = train.PATH.with_name("rtm-autoresearch-2477-revise.json")
    for path, digest in [
        (fit.PATH, LOCK),
        (train.PATH, score.FIT),
        (ref_path, study.LOCK),
        (train.parent.fit.PATH, train.PAIRS),
        (train.data.PATH, old.SOURCE),
    ]:
        assert train.model.sha(path) == digest
    weights = json.loads(fit.PATH.read_text())["weights"]
    assert set(weights) == {
        f"{tag}_{k}" for tag in ("trace", "reset") for k in train.READ
    }
    weights["live_internal"] = json.loads(train.PATH.read_text())["weights"][
        "live_internal"
    ]
    return weights, json.loads(ref_path.read_text())["profiles"]


def evaluate(pred, ref, draws):
    loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
    risk = dict(zip(pred, loss, strict=True))
    brier = {k: float(v.mean()) for k, v in risk.items()}
    for key in ("none", "full", "live_internal"):
        np.testing.assert_allclose(brier[key], ref["brier"][key], rtol=0, atol=1e-13)
    protected = {
        k: score.trial.compare(risk["none"] - risk[CANDIDATE], masks[k], draws)
        for k in score.PROTECT
    }
    return risk, masks, {"protected": protected, "brier": brier}


def decide(rows, profiles):
    assert len(rows) == 32 and len(profiles) == 2
    return all(
        r["lower"] is not None and r["lower"] > 0 for r in rows.values()
    ) and all(
        p["protected"][k]["mean"] >= 0 for p in profiles.values() for k in score.PROTECT
    )


def report(replay):
    weights, ref = material()
    ctx = old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(inputs(replay, ctx, stop), ctx, weights)
        loss, masks, profile = evaluate(pred, ref[name], ctx[-1])
        profiles[name] = {**profile, "audit": audit}
        for key in MAIN:
            for phase in score.TARGET:
                r, draw = study.contrast(
                    loss[key] - loss[CANDIDATE], masks[phase], ctx[-1]
                )
                rows[f"{name}/{key}/{phase}"] = r
                samples.append(draw)
    assert len(ctx[-1]) == 20000
    critical, lower = study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2486,
        "train": LOCK,
        "reference": study.LOCK,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": decide(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
