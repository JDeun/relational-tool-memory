"""R8015. Control the recheck budget before any refreshed value is visible."""

import numpy as np
import rtm_repair_memowitnessbound_policy as coarse
import rtm_repair_memowitnessbudget_policy as p
from rtm_repair_memomix_policy import ERROR
from rtm_repair_memomix_score import events
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law
from rtm_repair_memowitnessbound_score import gains

io, PINS = p.io, p.PINS
LOCK = "072179a2a42aa6cecc33bbd8de1bcbaf4036708e18f1bf629914a79cbce12093"
COMMIT = "929933578fdb4e5cabad4c8a02c32724e7360c5c"
DEST = p.file(8015, "score")


def probabilities(t, decision):
    if (
        t.shape != (13, 13, 13, 6, 2)
        or not np.isin(t, [0, 1, 2]).all()
        or not np.isin(t.sum(-1), [0, 2]).all()
    ):
        raise ValueError("Invalid pre-call allocation")
    i, j = np.indices((13, 13))
    profiles = np.eye(3)[np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))]
    old = law(12, RATES[:, 0])
    recent = law(12, RATES[:, 1])
    fresh = law(12, ERROR)
    joint = np.einsum("ia,ja,ijp->paij", old, recent, profiles)
    # Charge for every selected position, including rejections and aliases.
    budget = t.astype(float) / 2
    calls = np.einsum("ij,kq,ijkv->qv", joint.sum(0).mean(0), fresh, budget.sum(-1))
    both = decision[..., None] * budget.swapaxes(-1, -2)[..., None, :]
    weights = np.einsum("paij,kq,ijkscv->paqscv", joint, fresh, both, optimize=True)
    return joint.sum((2, 3)), weights, calls


def evaluate(x, a):
    action = x["action"][..., 0]
    tickets = a["tickets"]
    prior, update, calls = probabilities(tickets, action)
    before, after = np.moveaxis(x["endpoints"].astype(float), -2, 0)

    def avg(v):
        return v.reshape(2, 3, 16, 8, 2, 2, 8).mean(3)

    np.testing.assert_array_equal(before[..., 0, :], before[..., 1, :])
    start = events(0)
    start = (start[..., 0] - start[..., 1]).sum(-1)
    total = np.einsum(
        "pa,aqhb,mpfhbr->mfqr", prior, start, avg(before[..., 0, :]), optimize=True
    )
    g = np.repeat(total[..., None], 6, -1)
    for s in range(2):
        mass = events(s)[..., 1, :]
        signed = mass[..., 0] - mass[..., 1]
        delta = after[..., s, :] - before[..., s, :]
        for c in range(3):
            mask = (x["witness"][..., s] == c - 1)[..., None]
            g += np.einsum(
                "paqv,aqhb,mpfhbr->mfqrv",
                update[:, :, :, s, c],
                signed,
                avg(delta * mask),
                optimize=True,
            )
    groups = 0.5 + g / (2 * len(RATES))
    fields = groups.mean(2)
    summary = fields.mean(1)
    d = fields[..., 0, :1] - np.concatenate(
        (fields[..., 0, 1:2], fields[..., 1:, 0]), -1
    )
    gain = d.mean(1)
    prob = np.concatenate([adjusted(a) for a in np.split(d, [1, 7], axis=-1)], -1)
    guard = (groups[:, :, 3, 0, 0] - groups[:, :, 3, 0, 4]).mean(1)
    promote = (
        (gain[:, 0] >= 0.005)
        & (prob[:, 0] <= 0.05)
        & (guard >= -0.01)
        & (calls[:, 0].mean() <= 0.85)
        & (summary[:, 0, 0] >= summary[:, 0, 2] - 0.002)
    )
    internal = promote & ((gain[:, 1:7] >= 0.02) & (prob[:, 1:7] <= 0.05)).all(1)
    # The previous bound assigned probability 1/2 to each slot. Undo that
    # weighting, integrate over the unseen return, and then choose or skip.
    delta = gains(coarse.collapse(x["endpoints"], x["witness"]))
    options = 2 * np.einsum("mijkscr,ijksc->mijksr", delta, action)
    upper = summary[..., 4] + np.maximum(options.max(4), 0).sum((1, 2, 3))
    realized = summary[..., 4, None] + np.einsum(
        "mijksr,ijkvs->mrv", options, tickets / 2, optimize=True
    )
    np.testing.assert_allclose(realized, summary, rtol=0, atol=1e-12)
    if (summary.max(-1) > upper + 1e-12).any():
        raise ArithmeticError("Budget bound exceeded")
    return {
        "groups": groups,
        "summary": summary,
        "gain": gain,
        "adjusted": prob,
        "guard": guard,
        "promote": promote,
        "internal": internal,
        "calls": calls,
        "upper": upper,
    }


def report():
    if PINS[8014] != LOCK:
        raise ValueError("Budget changed")
    x = io.load(p.cal.DEST, PINS[8008])
    a = io.load(p.DEST, LOCK)
    return {
        "run": 8015,
        "registration": p.REG,
        "sources": [PINS[8008], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "rules": p.RULES,
        "readers": p.cal.READERS,
        "layout": "Model, field, fresh error, reader, allocation. Calls by fresh error and allocation. Upper selects skip, first or second using only the three audits and empirical law before response. Holm families of 2,12,2.",
    }, evaluate(x, a)


if __name__ == "__main__":
    io.save(DEST, *report())
