"""R2786–2788. Revert only the temporary-record to original-query conditional."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_regime_paths as data
import rtm_carry_online_current_pool_regimes_score as prior
import torch

gate = prior.gate
score = prior.score
MAIN = ("onset", "separate", "sameOnly", "full", "none")
REF = "d6362f2b5438067a5bba6acab25d9d8df3f53551922b3480bb69240434e8edf6"


def load(which, lock):
    path = data.PATHS[which]
    assert data.model.sha(path) == lock
    with np.load(path) as d:
        assert str(d["source"]) == data.SOURCE and str(d["split"]) == which
        c = d["checks"]
        assert c.shape == (5,) and c[:3].max() < 1e-11 and c[3] > 0 and c[4] < 1e-10
        stats = d["stats"]
    pooled = prior.load(data.SOURCE, which == "dev")
    assert stats.shape == (*pooled.shape[:-1], 2, 4)
    np.testing.assert_allclose(stats.sum(-2), pooled, atol=1e-11, rtol=0)
    return stats, pooled


def replace(b, f, stats, pooled):
    shared = prior.split(b, f, pooled)
    z0, h0, z1, h1 = np.moveaxis(stats, -1, 0)
    assert (z0 >= 0).all() and (z1 >= 0).all()
    np.testing.assert_array_equal(z0 == 0, z1 == 0)
    p0 = prior.ratio(h0, z0)
    p1 = prior.ratio(h1, z1)
    delta = z1 * (p0 - p1)
    restored = f + delta[..., 0]
    onset = f + delta[..., 1]
    separate = f + delta.sum(-1)
    # Change of relative mass between recovery and onset inside the pooled event.
    shift = z1[..., 0] - z1.sum(-1) * prior.ratio(z0[..., 0], z0.sum(-1))
    identity = shift * (p0[..., 0] - p0[..., 1])
    diff = separate - shared["sameOnly"]
    err = float(np.max(abs(diff - identity)))
    assert err < 1e-11
    outputs = {
        "return": restored,
        "onset": onset,
        "separate": separate,
        "sameOnly": shared["sameOnly"],
        "full": f,
        "none": b,
    }
    for pred in outputs.values():
        assert (
            np.isfinite(pred).all() and pred.min() >= -1e-11 and pred.max() <= 1 + 1e-11
        )
    return outputs, err


def report(replay, train_lock, dev_lock):
    load("train", train_lock)
    raw, pooled = load("dev", dev_lock)
    path = data.old.PATH.with_name("rtm-autoresearch-2703-regimes.json")
    assert data.model.sha(path) == REF
    ref = json.loads(path.read_text())
    ctx = gate.prev.prev.joint.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        _, _, active, b, f = gate.prev.run.prev.inputs(replay, ctx, stop)
        idx = (*np.indices(stop.shape), stop)
        stats = raw[idx]
        assert not stats[~active].any()
        pred, identity = replace(b, f, stats, pooled[idx])
        for v in pred.values():
            np.testing.assert_array_equal(v[~active], b[~active])
        n, err = score.trial.prefix.audit(
            np.stack(list(pred.values()), -1), ctx[1], ctx[2]
        )
        assert n > 0 and err < 1e-10
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        phases = ("all", *score.PROTECT)
        phase_means = {}
        for k in phases:
            means = {p: float(z[masks[k]].mean()) for p, z in risk.items()}
            for p in ("full", "none", "sameOnly"):
                assert (
                    abs(means[p] - ref["profiles"][name]["parts"][k]["loss"][p]) < 1e-13
                )
            phase_means[k] = means
        protected = {
            k: score.trial.compare(risk["none"] - risk["return"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        mass = data.prior.train.W
        w = mass[None, :, None] * active
        movement = {
            k: float(np.average(abs(v - f), weights=w)) for k, v in pred.items()
        }
        profiles[name] = {
            "protected": protected,
            "loss": phase_means,
            "movement": movement,
            "identity": identity,
            "error": err,
            "prefixes": n,
        }
        for k in MAIN:
            same = np.array_equal(pred[k], pred["return"])
            for phase in score.TARGET:
                r, draw = gate.cal.study.contrast(
                    risk[k] - risk["return"], masks[phase], ctx[-1]
                )
                tag = f"{name}/{k}/{phase}"
                rows[tag] = {**r, "identical": same}
                samples[tag] = draw
    return {
        "run": 2788,
        "training": train_lock,
        "dev": dev_lock,
        "reference": REF,
        **gate.finish(rows, samples, profiles, 20),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay(), *sys.argv[1:])
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
