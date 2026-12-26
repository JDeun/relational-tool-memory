"""R6485. Separate value of writes on actions and harm on read-only requests."""

import numpy as np
import rtm_repair_intent_score as score
import rtm_repair_routing_score as old

p = score.p
io = p.io
PINS = p.PINS
DEST = score.data.file(6485, "outcome")
GATES = (*p.GATES, "oracle", "reversed", "matchedRandom")
METRICS = ("action", "report", "change", "lost")


def mixture(gate):
    primary = gate[:, 0]
    oracle = np.zeros_like(primary)
    oracle[:, 0] = True
    freq = primary.mean((1, 2), keepdims=True)
    random = np.broadcast_to(freq, primary.shape)
    return np.concatenate(
        [gate, oracle[:, None], primary[:, None, ::-1], random[:, None]], 1
    )


def summarize(sign, off, target):
    # One finite distribution per model, seed, reader, ticket and population.
    out = np.empty((*sign.shape[:-2], 3))
    z = off[:, None, None, 1, :, None]
    truth = 1.0 - 2 * target.astype(float)[:, None]
    for m in range(sign.shape[0]):
        local = z[m, 0, ..., None, None]
        baseline = 0.5 + 0.5 * truth[..., None, None] * local
        for j in range(sign.shape[1]):
            row = sign[m, j]
            hit = 0.5 + 0.5 * truth[..., None, None] * row
            out[m, j, ..., 0] = hit.mean((-2, -1))
            out[m, j, ..., 1] = (local != row).mean((-2, -1))
            out[m, j, ..., 2] = np.maximum(0, baseline - hit).mean((-2, -1))
    return out


def evaluate(gate, action, report, off, target):
    # In every ticket, all four history signs are paired. Every no-write
    # action independent of those signs has the same expected joint reward.
    enabled = mixture(gate)
    q = enabled[:, :, 0]
    r = enabled[:, :, 1]
    t = gate.shape[-1]
    base = 0.5 + 0.5 * off[:, 1] * (1.0 - 2 * target.astype(float))
    joint = 0.61375 + np.einsum("mkt,mshtg->mkshg", q, action - 0.61375) / t
    no = np.zeros_like(report)
    no[..., 0] = base[:, None, None, :, None]
    literal = no.mean(3)[:, None] + np.einsum("mkt,mshtgc->mkshgc", r, report - no) / t
    return np.concatenate([joint[..., None], literal], -1)


def verdict(values):
    act = values[..., 0]
    internal = values[:, :, :, 0]
    controls = np.stack(
        [
            np.full_like(act[:, :, :, 0], 0.61375),
            act[:, :, :, old.policy.EXT].max(3),
            act[:, :, :, old.policy.MATCH].max(3),
        ],
        -1,
    )
    margin = internal[..., 0, None] - controls
    useful = (margin[..., 0] >= 0.03 - 1e-12) & (internal[..., 3] <= 1e-12)
    unique = (margin >= np.array([0.03, 0.01, 0.01]) - 1e-12).all(-1)
    return {"margin": margin, "useful": useful, "unique": unique}


def inputs():
    k = io.load(score.DEST, PINS[6484])
    u = io.load(old.DEST, PINS[6470])
    a, _, sign, c = old.inputs()
    np.testing.assert_array_equal(old.keys(a)[0], u["topic"])
    return k, u, sign, c


def report():
    k, u, sign, _ = inputs()
    result = summarize(sign, k["off"], u["topic"])
    values = evaluate(k["gate"], u["tickets"], result, k["off"], u["topic"])
    np.testing.assert_allclose(
        values[:, GATES.index("always"), ..., 0], u["rate"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        values[:, GATES.index("never"), ..., 0], 0.61375, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        values[:, GATES.index("oracle"), ..., 0], u["rate"], rtol=0, atol=1e-12
    )
    return {
        "run": 6485,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[k] for k in (6441, 6462, 6466, 6469, 6470, 6484)],
        "gates": GATES,
        "readers": old.policy.HEADS,
        "metrics": METRICS,
        "layout": "Model, gate, seed, reader, population, metric. Change compares signs to report off. Lost sums positive differences in ticket credit before averaging. Oracle uses intended task only. Matched random has primary mean activation independent of intent and ticket.",
    }, {"values": values, **verdict(values)}


if __name__ == "__main__":
    io.save(DEST, *report())
