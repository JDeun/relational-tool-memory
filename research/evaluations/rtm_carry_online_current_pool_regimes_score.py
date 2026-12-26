"""R2700–2703. Selectively withhold transfer across an inferred temporary-rule boundary."""

import json
import sys
from contextlib import redirect_stdout
from itertools import pairwise

import numpy as np
import rtm_carry_online_current_pool_conflict as gate
import rtm_carry_online_current_pool_regimes as reg
import torch

score = gate.score
MAIN = ("full", "none", "differentOnly", "massOnly", "conditionalOnly")
REF = "2dea84aa911a7ff7305ccffb2829ce95bd2a02e2a39c81656815cc15c6c16349"


def load(lock, held):
    assert reg.model.sha(reg.PATH) == lock
    with np.load(reg.PATH) as d:
        assert str(d["source"]) == reg.SOURCE
        checks = d["checks"]
        assert checks.shape == (2, 5) and checks[:, :3].max() < 1e-11
        assert checks[:, 3].min() > 0 and checks[:, 4].max() < 1e-10
        return d["dev" if held else "train"]


def ratio(pos, total):
    return np.divide(pos, total, out=np.zeros_like(pos), where=total > 0)


def split(b, f, features):
    reg.validate(features, b, f)
    z0, h0, z1, h1 = np.moveaxis(features, -1, 0)
    np.testing.assert_array_equal(z0 == 1, z1 == 1)
    a0, a1 = ratio(h0, z0), ratio(h1, z1)
    c0, c1 = ratio(b - h0, 1 - z0), ratio(f - h1, 1 - z1)
    np.testing.assert_allclose(z0 * a0 + (1 - z0) * c0, b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(z1 * a1 + (1 - z1) * c1, f, atol=1e-12, rtol=0)
    out = {
        "none": b,
        "full": f,
        "sameOnly": z1 * a0 + (1 - z1) * c1,
        "differentOnly": z1 * a1 + (1 - z1) * c0,
        "massOnly": z1 * a0 + (1 - z1) * c0,
        "conditionalOnly": z0 * a1 + (1 - z0) * c1,
    }
    for v in out.values():
        assert v.min() >= -1e-11 and v.max() <= 1 + 1e-11
    np.testing.assert_allclose(
        out["sameOnly"] + out["differentOnly"] - out["massOnly"], f, atol=1e-12, rtol=0
    )
    return out


def components(risk, mask):
    avg = {k: float(v[mask].mean()) for k, v in risk.items()}

    def steps(order):
        g = [avg[a] - avg[b] for a, b in pairwise(order)]
        np.testing.assert_allclose(
            sum(g), avg["none"] - avg["full"], atol=1e-14, rtol=0
        )
        return g

    return {
        "loss": avg,
        "massSameDifferent": steps(["none", "massOnly", "sameOnly", "full"]),
        "massDifferentSame": steps(["none", "massOnly", "differentOnly", "full"]),
        "conditionalsMass": steps(["none", "conditionalOnly", "full"]),
    }


def report(replay, lock):
    data = load(lock, True)
    path = reg.PATH.with_name("rtm-autoresearch-2635-propagate.json")
    assert reg.model.sha(path) == REF
    ref = json.loads(path.read_text())
    ctx = gate.prev.prev.joint.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        _, _, active, b, f = gate.prev.run.prev.inputs(replay, ctx, stop)
        stats = data[(*np.indices(stop.shape), stop)]
        assert not stats[~active].any()
        pred = split(b, f, stats)
        for v in pred.values():
            np.testing.assert_array_equal(v[~active], b[~active])
        n, err = score.trial.prefix.audit(
            np.stack(list(pred.values()), -1), ctx[1], ctx[2]
        )
        assert n > 0 and err < 1e-10
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        for k in ("full", "none"):
            np.testing.assert_allclose(
                risk[k].mean(), ref["profiles"][name]["brier"][k], atol=1e-13, rtol=0
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["sameOnly"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        part = {k: components(risk, masks[k]) for k in ("all", *score.PROTECT)}
        profiles[name] = {
            "audit": {"prefixes": n, "error": err},
            "protected": protected,
            "parts": part,
        }
        for key in MAIN:
            identical = np.array_equal(pred[key], pred["sameOnly"])
            for phase in score.TARGET:
                r, draw = gate.cal.study.contrast(
                    risk[key] - risk["sameOnly"], masks[phase], ctx[-1]
                )
                if identical:
                    assert r["mean"] == 0 and not np.any(draw)
                tag = f"{name}/{key}/{phase}"
                rows[tag] = {**r, "identical": identical}
                samples[tag] = draw
    return {
        "run": 2703,
        "reference": REF,
        "source": lock,
        **gate.finish(rows, samples, profiles, 20),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
