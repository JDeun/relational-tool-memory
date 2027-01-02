"""R7264. Keep all plausible archive repairs through the answer readout."""

import numpy as np
import rtm_repair_gainpair_score as base
import rtm_repair_valuegrid_policy as last
import rtm_repair_writevalue_fit as dev

io, PINS, gain, use = dev.io, dev.PINS, dev.gain, dev.use
REG = "3de66d76b127a2ffa69a6fa0fa66d66e6fe48fde"
PANELS = (7186, 7201, 7225)
SOURCES = (
    7159,
    7186,
    7187,
    7188,
    7192,
    7195,
    7201,
    7202,
    7203,
    7207,
    7210,
    7225,
    7226,
    7227,
    7231,
)
METHODS = (
    "softFusion",
    "softRelation",
    "meanMargin",
    "collapsed",
    "hardFusion",
    "softDirect81",
    "meanDirect81",
    "hardRelation",
    "off",
    "hardDirect141",
)
PATH = use.PATH
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-softread-{label}.json"


DEST = file(7264, "policy")


def beliefs(q, estimate, matches, calls, state):
    # Preserve posterior mass separately for each relative edit. The absolute
    # index addresses the corresponding physical replay, never the answer.
    confidence = use.decide(q, estimate, matches, calls, state)["confidence"]
    h = use.old.H
    result = np.empty((*PATH, 4))
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        dest = result[:, w, v, b, t]
        perm = ((h[w] * h)[:, None] == h).all(-1).argmax(1)
        for n in range(3):
            k, s = np.nonzero(calls[:, w, v, b, t] == n)
            val = q[w, s]
            m = use.old.prior(val)
            if n:
                r = matches[w, v, b, s]
                if n == 1:
                    m *= np.where(h[:, v] == r[:, None], 0.8, 0.2)
                else:
                    m = use.old.posterior(
                        val, v, r, matches[w, 1 - v, t, s], estimate[k, None]
                    )
            dest[k, s] = (m / m.sum(-1, keepdims=True))[:, perm]
    same = np.take_along_axis(result, state[..., None], -1)[..., 0]
    if not np.allclose(same, confidence, atol=EPS, rtol=0):
        raise ValueError("Incorrect posterior for the committed action")
    return result


def branch_votes(slot, prob, state, margins, off, d, e):
    if (
        slot.shape != (128,)
        or not np.isin(slot, range(16)).all()
        or prob.shape != (*PATH, 4)
        or not (prob >= 0).all()
        or not np.allclose(prob.sum(-1), 1, rtol=0, atol=EPS)
        or state.shape != PATH
        or not np.isin(state, range(4)).all()
        or margins.shape != (2, 4, 128)
        or d.shape != e.shape
        or d.shape != (4, 128)
        or off.shape != (128,)
        or not np.isfinite(margins).all()
        or not np.isfinite(off).all()
        or not (abs(d) + abs(e) <= 1 + EPS).all()
    ):
        raise ValueError("Invalid counterfactual inputs")
    g, h = np.array(gain.PAIRS).T
    direct = off[:, None] + d[..., None] * g + e[..., None] * h
    rel, fused = margins
    f = np.tanh(fused / 2)
    values = np.concatenate(
        [np.stack([f, np.tanh(rel / 2), fused], -1), np.tanh(direct / 2), direct], -1
    )
    # (ticket, path, state) @ (ticket, state, method), with one fixed tie rule.
    weight = prob.reshape(-1, 16, 4)[:, slot].transpose(1, 0, 2)
    mixed = weight @ values.transpose(1, 0, 2)
    fixed = state.reshape(-1, 16)[:, slot].T
    certain = np.take_along_axis(weight, fixed[..., None], -1)[..., 0]
    sf = f[fixed, np.arange(128)[:, None]]
    flat = certain * sf + (1 - certain) * (f.sum(0)[:, None] - sf) / 3
    result = np.empty((128, len(fixed[0]), 167), dtype=np.int8)
    result[:, :, :3] = gain.base.vote(mixed[:, :, :3])
    result[:, :, 3] = gain.base.vote(flat)
    result[:, :, 4] = gain.base.vote(fused[fixed, np.arange(128)[:, None]])
    for i in range(3, 165):
        result[:, :, i + 2] = gain.base.vote(mixed[:, :, i])
    return result.swapaxes(0, 1).reshape(*PATH[:-1], 128, 167)


def inputs(n):
    if n not in PANELS:
        raise ValueError("Unknown development panel")
    stop = {7186: dev.first, 7201: dev.second}.get(n)
    src = stop.src.panel.src if stop else last.src
    data = io.load(src.DEST, PINS[n])
    grid = io.load(stop.src.DEST if stop else last.DEST, PINS[n + 6])
    act = io.load(stop.DEST, PINS[n + 9]) if stop else grid
    state = act["state" if stop else "stopState"][..., 1, :]
    estimate = io.load(dev.cal.DEST, PINS[7159])["estimate"][1]
    args = (grid["q"], estimate, grid["matches"], act["calls"][..., 1, :], state)
    slot = data["index"][:, :2] @ np.array([2, 1])
    models = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(n + 1 + j, name), PINS[n + 1 + j])
        d, a = dev.signals(data, raw["hidden"])
        e = a * (1 - abs(d))
        x = gain.base.margin(raw["logits"])
        off = x[0]
        margins = x[24:32].reshape(2, 4, 128)
        bank = grid["bank"][j]
        if not np.array_equal(
            gain.base.vote(margins), bank[:, [45, 46]].swapaxes(0, 1)
        ):
            raise ValueError("Counterfactual stages do not match previous votes")
        fixed = np.concatenate((bank, gain.grid(off, d, e)), 1)
        models.append(((margins, off, d, e), fixed))
    return slot, args, models


def predict(slot, args, models):
    prob = beliefs(*args)
    state = args[-1]
    result = np.empty((2, *PATH[:-1], 128, 310), dtype=np.int8)
    for j, (signals, bank) in enumerate(models):
        result[j, ..., :167] = branch_votes(slot, prob, state, *signals)
        hard = bank[:, [45, 13, *base.DIRECT]].swapaxes(1, 2)
        result[j, ..., 167:] = hard[state[..., slot], np.arange(128)]
    return prob, result


def report():
    rows = [predict(*inputs(n)) for n in PANELS]
    return {
        "run": 7264,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "panels": PANELS,
        "columns": METHODS,
        "pairs": gain.PAIRS,
        "direct": base.DIRECT,
        "layout": "Posterior indexed by absolute state of the matching captured intervention. Votes by panel, model, path, ticket, method. All four orientations use the same purchased observations and two display orders. Direct controls can reuse one neutral pair of passes.",
    }, {"prob": np.stack([x[0] for x in rows]), "votes": np.stack([x[1] for x in rows])}


if __name__ == "__main__":
    io.save(DEST, *report())
