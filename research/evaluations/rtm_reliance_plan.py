"""R5946. Freeze all history-specific acquisitions and conditional answer tables."""

import json

import numpy as np
import rtm_exemplar_plan as prior
import rtm_exemplar_score as calibrated
import rtm_reliance_audit as audit
import rtm_reliance_policy as policy
import rtm_reliance_source as src
from rtm_prefix_locks import PINS

io = src.io
data = src.data
DEST = data.file(5946, "reliance-plan")
REG = data.REG


def check(i, m, v, x, info):
    name = prior.source.data.plan.MODELS[i]
    if not (
        m["revision"] == src.base.metadata(i)["revision"]
        and m["registration"] == REG
        and m["seal"] == src.seal.digest({k: x[k] for k in src.seal.INPUTS})
        and m["name"] == name
        and m["source"] == PINS[5942 + i]
        and m["run"] == 5944 + i
        and m["ordinary"] == [6, 0]
        and tuple(m["arms"]) == policy.ARMS[:5]
    ):
        raise ValueError("Incompatible last-block pass")
    return {
        **audit.verify(x, info["related"], v, m),
        "changedStates": audit.state_cycle(v),
    }


def one(i, dev, y):
    x, info = src.build(i)
    name = prior.source.data.plan.MODELS[i]
    f = data.file(5944 + i, "transfer-" + name)
    v = io.load(f, PINS[5944 + i])
    review = check(i, json.loads(f.read_text()), v, x, info)
    z = src.links.direct(x)
    np.testing.assert_allclose(
        z[:40], dev["features"][i, :, 0, 0, :, :5], atol=1e-12, rtol=0
    )
    prior_full = policy.prior_score(z, dev, i, 4)
    prior_base = policy.prior_score(z, dev, i, 7)
    moves, delta = policy.shifts(v)
    trained = policy.calibrate(prior_full, prior_base, delta, y)
    tables = policy.freeze(trained)
    return review, {
        **info,
        **trained,
        **tables,
        "direct": z,
        "full": prior_full,
        "base": prior_base,
        "moves": moves,
        "shift": delta,
    }


def report():
    # Only the previous development and calibration captures supply labels here.
    dev = io.load(prior.DEST, PINS[5934])
    y = io.load(calibrated.DEST, PINS[5936])["truth"]
    reviews, rows = zip(*(one(i, dev, y) for i in range(2)), strict=True)
    arrays = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    arrays.update(policy.trust.policies())
    np.testing.assert_array_equal(
        arrays["mask"][:, :9],
        np.broadcast_to(arrays["mask"][:, :1], arrays["mask"][:, :9].shape),
    )
    return {
        "run": 5946,
        "sources": [PINS[n] for n in (5934, 5936, 5941, 5942, 5943, 5944, 5945)],
        "registration": REG,
        "audit": reviews,
        "arms": policy.ARMS,
        "policies": policy.trust.POLICIES,
        "models": prior.source.data.plan.MODELS,
        "axes": "prior=model,arm,tool,inspection,remaining. conditional inserts true error index before remaining. weight=model,arm,policy,history,tool,inspection,report. mask and value omit report. Moves include original training and calibration sets.",
    }, arrays


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
