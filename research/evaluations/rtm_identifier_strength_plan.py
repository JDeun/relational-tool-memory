"""Read a continuous signed strength through the frozen semantic decoder, then lock probes."""

import json

import numpy as np
import rtm_identifier_filter as history
import rtm_identifier_plan as first

data = first.data
io = first.io
pred = first.pred
REG = "82f5403c112526453f39d3d43b2f6a96e61224c3"
PLAN = "71d15362b92998a3f947dad0645a41280d710f5da81082db19794bac94ad7489"
LOCKS = (
    "bee0428a3f941ff95957cb9f42ee4551de63e6e0f1035ceadf6ba766dfa65f6e",
    "71e1d7c71a09242273190f63c88ad4f69428ddafa10f5368e2b1a0c379bc189a",
)
ARMS = (
    "gated",
    "probability",
    "linear",
    "direct",
    "table",
    "directMean",
    "noWrite",
    "product",
    "outer",
    "cosine",
)
REFERENCE = ("rtm", "rtm", "rtm", *ARMS[3:])
DEST = data.file(5861, "plan")


def signed(delta, endpoint, scale, orders):
    # Use the identical two-direction ridge fit and full-strength norm per row.
    one, flip, _ = orders
    x = pred.aligned(endpoint, one, flip)
    lengths = np.linalg.norm(x, axis=1)
    if (lengths <= 0).any():
        raise ArithmeticError("Zero endpoint")
    u = x / lengths[:, None]
    design = np.stack((u[:64], -u[:64]), axis=1).reshape(128, -1)
    target = ((2 * pred.Y.astype(float) - 1)[:, None] * [1.0, -1.0]).ravel()
    coef = design.T @ np.linalg.solve(design @ design.T + np.eye(128), target)
    base = (u[64:] @ coef) * scale
    selected = np.argsort(one)[64:]
    signs = 1.0 - 2.0 * flip[64:]
    logits = np.empty((len(delta), 48))
    for j, v in enumerate(delta):
        logits[j] = (
            (v[selected].astype(float) * signs[:, None] / lengths[64:, None]) @ coef
        ) * scale
    return base, logits


def arrange(base, internal, p0, q):
    q = np.asarray(q)
    signed_strength = (1 - 2 * q)[:, None]
    # Dimensions [history,method,observed direction,question].
    pre = q[:, None, None, None] + signed_strength[:, None, None, :] * p0[None]
    for i, logits in enumerate((internal, signed_strength * base)):
        prob = pred.cal.sigmoid(logits)
        pre[:, 2 * i] = np.stack((prob, 1 - prob), axis=1)
    order = []
    mask = []
    for rate in q:
        out = pred.policy.plan(p0, q=rate)
        order.append(out["order"])
        mask.append(out["mask"])
    mask = np.stack(mask)
    order = np.stack(order)
    for k in (1, 2):
        np.testing.assert_array_equal(mask[:, 0], mask[:, k])
    np.testing.assert_array_equal(mask[:, :, 0], mask[:, :, 1])
    return {
        "base": base,
        "internal": internal,
        "pre": pre,
        "mask": mask,
        "order": order,
        "p0": p0,
    }


def compute(i, plan, dist):
    name = first.MODELS[i]
    path = data.file(5859 + i, "strength-" + name)
    v = io.load(path, LOCKS[i])
    m = json.loads(path.read_text())
    if (
        m["registration"] != REG
        or m["source"] != first.LOCKS[i]
        or m["ordinary"] != [6, 0]
        or m["restored"] != 0
        or m["odd"] > 0.001
        or m["replayError"] > 0.001
        or max(m["liveError"]) > 0.001
        or m["rounding"] > 0.0001
    ):
        raise ValueError("Invalid signed replay")
    for k in ("q", "state", "mass"):
        np.testing.assert_allclose(dist[k], v[k], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(v["history"], history.grid())
    np.testing.assert_allclose(v["strength"], 1 - 2 * dist["q"], atol=1e-14, rtol=0)
    base, internal = signed(
        v["delta"], v["endpoint"], plan["scale"][i, 0], data.orders()
    )
    p0 = plan["prob"][i, [pred.ARMS.index(s) for s in REFERENCE]]
    np.testing.assert_allclose(pred.cal.sigmoid(base), p0[0, 0], atol=1e-9, rtol=0)
    np.testing.assert_allclose(internal, -internal[::-1], atol=1e-6, rtol=0)
    return arrange(base, internal, p0, dist["q"])


def report():
    plan = io.load(first.DEST, PLAN)
    grid = history.grid()
    dist = history.posterior(grid)
    a, b = [compute(i, plan, dist) for i in range(2)]
    raw = {k: np.stack([a[k], b[k]]) for k in a}
    return {
        "registration": REG,
        "plan": PLAN,
        "run": 5861,
        "arms": ARMS,
        "models": first.MODELS,
        "sources": LOCKS,
        "axes": "pre,mask,order: model,history,method,observed direction,question. p0 excludes history.",
    }, {**raw, **dist, "history": grid}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
