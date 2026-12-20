"""R5725. Exact cost and archived replay under joint relabeling of both traces."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_timescore as previous
from rtm_carry_online_budget_confirmation_source_order_paths import (
    enumerate_paths,
    events,
)

frozen = previous.frozen
paired = frozen.paired
source, check = previous.source, previous.check
REG = "b01d6887f78336f59edd4b242aa321e164a507a4"
LOCK = "92926ba87a704fd396ea5420126956ad475163d7abcab4b5e3284dbfc93ca176"
DEST = check.ROOT / "rtm-autoresearch-5725-confirmation-source-order_symmetry.json"
RAW = DEST.with_suffix(".npz")
RATES = previous.RATES
ARMS = (
    "hidden",
    "avgHidden",
    "direct",
    "avgDirect",
    "pattern",
    "count",
    "whole",
    "trainFilter",
    "informed",
)
FIELDS = ("loss", "brier", "check", "estimateMSE", "decisionChange")
KEYS = (
    "run",
    "registration",
    "source",
    "rates",
    "arms",
    "fields",
    "price",
    "margin",
    "seeds",
    "names",
)
PRICE = previous.scored.PRICE
EPS = 0.001
CAT = frozen.data.CATALOG


def orbit(catalog):
    # For each mask, flip both archived directions at the same event.
    masks = np.array(list(np.ndindex(2, 2, 2)))
    bits = catalog[:, None] ^ masks[None, :, None]
    index = bits.reshape(len(catalog), 8, 6) @ np.array([32, 16, 8, 4, 2, 1])
    np.testing.assert_array_equal(catalog[index], bits)
    return index


def pool(table, index):
    # Canonical summation order makes all aliases bitwise identical.
    return np.ascontiguousarray(table[..., np.sort(index, axis=1)]).mean(-1)


def readers():
    table = frozen.readers()
    index = orbit(CAT)
    estimates = []
    for name in ("hidden", "direct", "pattern", "count", "whole", "trainFilter"):
        q = table[:, :, previous.ARMS.index(name)]
        estimates.append(q)
        if name in ("hidden", "direct"):
            estimates.append(pool(q, index))
    base = np.stack(estimates, axis=2)
    values = []
    for r in RATES:
        p = frozen.controls.filtering(CAT, r)
        informed = np.broadcast_to(p, base[:, :, :1].shape)
        values.append(np.concatenate((base, informed), axis=2))
    return np.stack(values), index


def use(q):
    if not ((q >= 0) & (q <= 1)).all():
        raise ValueError("Invalid coupling estimate")
    return 1 / 24 + q**2 / 6 > PRICE


def exact_law(rate):
    law = enumerate_paths(CAT, rate)
    event, moved, yes, active = events()
    joint = law.T @ event[np.arange(16) % 2]
    mass = law.sum(0)
    prob = law[1::2].sum(0) / mass
    np.testing.assert_allclose(joint.sum(1), mass, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        prob, frozen.controls.filtering(CAT, rate), atol=1e-14, rtol=0
    )
    return law, joint, mass, prob, moved, yes, active


def evaluate(q, rate):
    law, joint, mass, p, moved, yes, active = exact_law(rate)
    eligible = use(q)
    ask = eligible[..., None] & active
    same = np.where(yes, (1 + q[..., None]) / 2, (1 - q[..., None]) / 6)
    other = np.where(yes, (1 - q[..., None]) / 2, (1 + q[..., None]) / 6)
    pred = np.where(ask[..., None], np.stack((same, other), -1), active[:, None] * 0.25)
    brier = ((pred - moved) ** 2).sum(-1)
    loss = brier + PRICE * ask
    # Independent conditional-risk formula, including threshold crossings.
    closed = 0.25 + np.where(
        eligible, PRICE * 2 / 3 - 1 / 36 + ((p - q) ** 2 - p**2) / 9, 0
    )
    np.testing.assert_allclose(
        (loss * joint).sum(-1), closed * mass, rtol=0, atol=1e-13
    )
    original = np.array([0, 0, 2, 2, 4, 5, 6, 7, 8])
    changed = ask != ask[:, :, original]
    metrics = np.stack(
        (
            (loss * joint).sum((-1, -2)),
            (brier * joint).sum((-1, -2)),
            (ask * joint).sum((-1, -2)),
            (((p - q) ** 2) * mass).sum(-1),
            (changed * joint).sum((-1, -2)),
        ),
        axis=-1,
    )
    for i in (0, 2):
        reduction = metrics[:, :, i, 3] - metrics[:, :, i + 1, 3]
        np.testing.assert_allclose(
            reduction,
            (((q[:, :, i] - q[:, :, i + 1]) ** 2) * mass).sum(-1),
            rtol=0,
            atol=1e-12,
        )
    if (metrics[..., 0] - metrics[:, :, -1:, 0]).min() < -1e-12:
        raise ArithmeticError("Below oracle")
    return metrics, law, joint, p, closed


def replay(q):
    source.prev.verify(frozen.DEST, previous.LOCK)
    with np.load(frozen.RAW) as src:
        idx = src["index"]
        c = src["classes"][:, 3:]
        replies = src["replies"][:, 3:]
        old = src["ask"]
    active, _peer, pair, hist = paired.prepare(c)
    means = np.concatenate(
        [
            np.moveaxis(t[..., i], -1, 0)
            for t, i in zip(q, np.split(idx, 3), strict=True)
        ]
    )
    ask = paired.decisions(active, means)
    need = ask.any((2, 3, 4))
    if (need & (replies == "")).any():
        raise ValueError("Missing selected reply")
    options = np.array(frozen.data.base.options(frozen.CH[1]))[pair]
    if not (options[need] == replies[need, None]).any(-1).all():
        raise ValueError("Invalid diagnostic")
    bit = np.take_along_axis(paired.transfer.CODES[c[..., 5]], pair[..., None], -1)[
        ..., 0
    ]
    yes = need & ((replies == options[..., 1]) == bit)
    post = paired.forecast(hist, yes, active, means, ask)
    with np.load(previous.RAW) as src:
        y = src["labels"]
        loss, brier, _ = previous.scored.score(post, ask, c, y)
        archived = src["loss"]
    for j, name in enumerate(ARMS):
        if name.startswith("avg"):
            continue
        k = previous.ARMS.index(name)
        np.testing.assert_array_equal(ask[..., j], old[..., k])
        np.testing.assert_allclose(loss[..., j], archived[..., k], atol=1e-12, rtol=0)
    changed = ask != ask[..., [0, 0, 2, 2, 4, 5, 6, 7, 8]]
    target = np.repeat(q[:, :, :, -1, :], previous.N, axis=0)
    truth = np.take_along_axis(target, idx[:, None, None, None], axis=-1)
    fields = np.stack(
        (
            loss.mean(1),
            brier.mean(1),
            ask.mean(1),
            (means - truth) ** 2,
            changed.mean(1),
        ),
        axis=-1,
    )
    return fields.reshape(3, previous.N, 2, 3, len(ARMS), len(FIELDS)), ask


def gates(exact, archive):
    a, b = exact.mean(0)[..., 0], archive.mean((0, 1))[..., 0]
    return np.stack(
        (
            (a[..., 0] - a[..., 1] >= EPS) & (b[..., 1] <= b[..., 0] + 1e-12),
            a[..., 4] - a[..., 1] >= EPS,
            a[..., 3] - a[..., 1] >= EPS,
        ),
        -1,
    )


def report():
    source.prev.verify(previous.DEST, LOCK)
    q, index = readers()
    exact, laws, events, p, closed = map(
        np.stack,
        zip(*(evaluate(t, r) for r, t in zip(RATES, q, strict=True)), strict=True),
    )
    archive, ask = replay(q)
    passed = gates(exact, archive)
    spread = np.ptp(q[..., index], axis=-1)
    np.testing.assert_array_equal(spread[:, :, :, [1, 3, 4, 5, 7, 8]], 0)
    doc = {
        "run": 5725,
        "registration": REG,
        "source": LOCK,
        "rates": RATES,
        "arms": ARMS,
        "fields": FIELDS,
        "price": PRICE,
        "margin": EPS,
        "seeds": frozen.live.SEEDS,
        "names": paired.transfer.frozen.NAMES,
        "passed": passed.all((0, 1)).tolist(),
        "aliasesPerMean": 8,
        "newTargets": 0,
        "axes": {
            "estimates/spread/closed": "rate model seed arm history",
            "orbit": "history flip mask",
            "paths": "rate path history joint probability",
            "joint": "rate history event joint probability",
            "conditional": "rate history posterior on coupled state",
            "exact": "rate model seed arm field",
            "replay": "rate archived group model seed arm field",
            "ask": "archived group episode model seed arm",
            "gates": "model seed improvement/beatsPattern/beatsAveragedDirect",
        },
    }
    return doc, {
        "estimates": q,
        "spread": spread,
        "closed": closed,
        "orbit": index,
        "paths": laws,
        "joint": events,
        "conditional": p,
        "exact": exact,
        "replay": archive,
        "ask": ask,
        "gates": passed,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(*report(), DEST, KEYS)
