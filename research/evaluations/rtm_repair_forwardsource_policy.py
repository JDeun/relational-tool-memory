"""R7378. Learn which of two observationally equivalent sources to follow."""

import numpy as np
import rtm_repair_forward_policy as base

io, PINS, src = base.io, base.PINS, base.src
REG = "186164c6ee0c25c8eaaa69ae48f92892f8925017"
SOURCES = (7369, 7372)
RATES = np.array([[0.95, 0.65], [0.65, 0.95]])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-forwardsource-{label}.json"


DEST = file(7378, "policy")


def observed():
    """First observation law. Marginalize the local hidden rule."""
    h, q = RATES.T
    records = np.stack(
        (0.75 * h, 0.75 * (1 - h), np.full(2, 0.125), np.full(2, 0.125)), 1
    )
    x = records[:, :, None] * np.stack((q, 1 - q), 1)[:, None, :]
    return (x + x[:, [1, 0, 3, 2], ::-1]) / 2


def likelihood():
    q = RATES[:, 1]
    agree = q * q + (1 - q) ** 2
    n = np.arange(8)[:, None]
    return agree**n * (1 - agree) ** (7 - n)


def decide(values):
    diff = values[:, 1] - values[:, 0]
    return 0.5 + 0.5 * np.sign(diff)


def update(split, aligned):
    if (
        split.shape != (16, 4)
        or aligned.shape != (16, 2)
        or not np.isin(aligned, np.arange(4)).all()
    ):
        raise ValueError("Missing history or inspection hypothesis")
    if np.take_along_axis(split, aligned, axis=1).any() or np.any(
        aligned[:, 0] == aligned[:, 1]
    ):
        raise ValueError("Inspection must identify opposite intact histories")
    follow = np.broadcast_to(aligned[:, None], (16, 4, 2))
    keep = np.where(split[:, :, None], follow, np.arange(4)[None, :, None])
    return np.stack((keep, follow), -1)


def freeze(inputs, d, stored):
    route = d["index"][:, :2] @ np.array([2, 1])
    rule = update(inputs["split"], inputs["aligned"])
    raw = stored["raw"]
    np.testing.assert_array_equal(raw[:, :, 1, :, 3], raw[:, :, 0, :, 3])
    if not np.all(raw[..., 0] == raw[:, :1, :1, :, 0]):
        raise ValueError("Inactive decisions differ")
    agree = inputs["agree"]
    if not (agree.sum(1) == 1).all() or not (agree.sum(2) == 1).all():
        raise ValueError("Inspections must identify both alternatives")
    if not agree[:, 0, 0].all():
        raise ValueError("Clean inspection conflict")
    weights = likelihood()
    # Read the corrected uninspected vote once. Never combine the observation twice.
    idx = np.arange(128)[:, None, None, None]
    state = rule[route]
    inside = np.stack([bank[state, idx] for bank in raw[:, :, 0, :, 3]])
    direct = np.sign(d["score"][0])[state, idx].astype(np.int8)
    return {
        **inputs,
        "observable": observed(),
        "likelihood": weights,
        "choose": decide(weights),
        "update": rule,
        "inside": inside,
        "direct": direct,
        "off": raw[:, 0, 0, :, 0],
        "passed": stored["passed"],
    }


def inputs():
    return io.load(src.DEST, PINS[7369]), io.load(base.DEST, PINS[7372])


def report():
    from rtm_repair_forwardsource_tools import second

    d, x = inputs()
    return {
        "run": 7378,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Second probe and first-probe alignment from past candidates. Observable first law by environment, sign pair and observed direction. Choice of inspection vs consensus by 0..7 peer agreements. Inside by model, ticket, original state, observation, keep or follow. Direct omits model axis.",
    }, freeze(second(d), d, x)


if __name__ == "__main__":
    io.save(DEST, *report())
