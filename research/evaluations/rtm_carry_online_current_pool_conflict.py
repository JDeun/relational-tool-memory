"""R2675–2680. Switch propagation only on opposite observable revisions."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_calibrate_score as cal
import torch

prev = cal.prev
score = cal.score
MAIN = (
    "direct",
    "relationOff",
    "constant",
    "linearized",
    "local",
    "channel",
    "features",
    "original",
    "full",
    "trace_mlp",
)
EPS = 1e-12


def conflict(b, local, full):
    first = local - b
    second = full - local
    return ((first > EPS) & (second < -EPS)) | ((first < -EPS) & (second > EPS))


def select(raw, gate):
    pred = {k: raw[k] for k in ("full", "none", "trace_mlp")}
    pred["original"] = raw["internal"]
    for k in ("internal", *MAIN[:7]):
        pred[k] = np.where(gate, raw[k], raw["full"])
    return pred


def material(replay, lock):
    path = cal.fit.PATH.with_name("rtm-autoresearch-2635-propagate.json")
    assert cal.fit.prev.data.model.sha(path) == lock == cal.REF
    ref = json.loads(path.read_text())
    assert ref["train"] == cal.fit.HEADS
    ctx, _, data = prev.material(replay, ref["train"])
    return ctx, data, ref


def partition(gate, delta, masks):
    # Integrate delivery paths exactly before attributing the all-request gain.
    prob = np.einsum("hpt,p->ht", gate, prev.train.W).reshape(delta.shape)
    groups = {k: masks[k] for k in ("change", "fault", "returnedRule", "returnedFault")}
    counts = sum(m.astype(int) for m in groups.values())
    assert counts.max() == 1
    groups["remainder"] = counts == 0
    stats = {}
    for k, m in groups.items():
        assert m.any()
        stats[k] = {
            "n": int(m.sum()),
            "frequency": float(prob[m].mean()),
            "gain": float(delta[m].mean()),
            "contribution": float(delta[m].sum() / delta.size),
        }
    np.testing.assert_allclose(
        sum(r["contribution"] for r in stats.values()), delta.mean(), atol=1e-14, rtol=0
    )
    stats["all"] = {
        "n": delta.size,
        "frequency": float(prob.mean()),
        "gain": float(delta.mean()),
    }
    return stats


def evaluate(ctx, name, active, pred, gate, ref, main, rows, samples):
    assert set(pred) == {"internal", "none", *main}
    assert gate.shape == active.shape and not gate[~active].any()
    for p in pred.values():
        np.testing.assert_array_equal(p[~active], pred["none"][~active])
    n, err = score.trial.prefix.audit(
        np.stack([gate, *pred.values()], -1), ctx[1], ctx[2]
    )
    assert n > 0 and err < 1e-10
    loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
    risk = dict(zip(pred, loss, strict=True))
    brier = {k: float(v.mean()) for k, v in risk.items()}
    for k in ("none", "full", "trace_mlp", "original"):
        refkey = "internal" if k == "original" else k
        np.testing.assert_allclose(
            brier[k], ref["profiles"][name]["brier"][refkey], atol=1e-13, rtol=0
        )
    protected = {
        k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
        for k in score.PROTECT
    }
    stats = partition(gate, risk["full"] - risk["internal"], masks)
    for key in main:
        identical = np.array_equal(pred[key], pred["internal"])
        for phase in score.TARGET:
            r, draw = cal.study.contrast(
                risk[key] - risk["internal"], masks[phase], ctx[-1]
            )
            if identical:
                assert r["mean"] == 0 and not np.any(draw)
            tag = f"{name}/{key}/{phase}"
            rows[tag] = {**r, "identical": identical}
            samples[tag] = draw
    return {
        "audit": {"prefixes": n, "error": err},
        "protected": protected,
        "brier": brier,
        "partition": stats,
    }


def finish(rows, samples, profiles, size):
    assert len(rows) == len(samples) == size and len(profiles) == 2
    assert all(len(v) == 20000 for v in samples.values())
    critical = cal.bounds(rows, samples)
    passed = all(
        r["lower"] is not None and r["lower"] > 0 for r in rows.values()
    ) and all(
        p["protected"][k]["mean"] >= 0 for p in profiles.values() for k in score.PROTECT
    )
    return {"profiles": profiles, "critical": critical, "rows": rows, "pass": passed}


def report(replay, lock):
    ctx, data, ref = material(replay, lock)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        raw, _ = prev.forecasts(replay, ctx, stop, data)
        active = prev.run.prev.inputs(replay, ctx, stop)[2]
        gate = conflict(raw["none"], raw["local"], raw["full"])
        pred = select(raw, gate)
        profiles[name] = evaluate(
            ctx, name, active, pred, gate, ref, MAIN, rows, samples
        )
    return {"run": 2680, "reference": lock, **finish(rows, samples, profiles, 40)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
