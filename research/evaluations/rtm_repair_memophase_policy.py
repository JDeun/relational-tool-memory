"""R7728. Break two-tick observation aliasing without buying extra checks."""

import numpy as np
import rtm_repair_memoselective_data as src
from rtm_repair_memodepend_policy import execute

io, PINS = src.io, src.PINS
REG = "55468e0887791a5aa4b18c6022a88715e4aa0f0f"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memophase-{label}.json"


DEST = file(7728, "policy")
METHODS = (
    "offset discount",
    "offset fixed",
    "offset hold",
    "odd discount",
    "even discount",
    "offset oracle",
)
BITS = np.array(list(np.ndindex(2, 2)), np.int8)


def laws(p):
    if not 0.25 < p < 0.5:
        raise ValueError("Invalid rate")
    c = np.array([0.0, 2 * p - 0.5])
    law = np.stack((1 - 2 * p + c, p - c, p - c, c), 1)
    np.testing.assert_allclose(law @ BITS, p)
    return law


def intervals(p):
    # XOR convolution from any last known version, for gaps of 0..3 ticks.
    one = laws(p)
    out = np.zeros((4, 2, 4))
    out[0, :, 0] = 1
    for d in range(3):
        for j in range(4):
            out[d + 1] += one[:, j, None] * out[d, :, np.arange(4) ^ j].T
    np.testing.assert_allclose(out[2, 0], out[2, 1], atol=1.0e-14, rtol=0)
    return out


def schedule():
    t = np.arange(1, 65)
    offset = (t % 4 == 2) | (t % 4 == 3)
    table = np.stack((offset, offset, offset, t % 2 == 1, t % 2 == 0, offset), 1)
    np.testing.assert_array_equal(table.reshape(32, 2, 6).sum(1), 1)
    return table


def path(start, truth, p, table):
    n = len(start)
    prob = intervals(p)
    last = np.repeat(start[:, None], 5, axis=1)
    seen = np.zeros(5, int)
    chosen = np.empty((n, 64, 5), np.int8)
    state = np.full((n, 5), 0.5)
    belief = np.empty((n, 64, 5))
    for i, checks in enumerate(table[:, :5]):
        for m in np.flatnonzero(checks):
            d = i + 1 - seen[m]
            evidence = truth[:, i] ^ last[:, m]
            prior = state[:, m]
            if m != 1:
                prior = (15 * prior + 0.5) / 16
            w0 = prior * prob[d, 0, evidence]
            w1 = (1 - prior) * prob[d, 1, evidence]
            if not ((w0 + w1) > 0).all():
                raise ArithmeticError("Impossible reply")
            state[:, m] = w0 / (w0 + w1)
            last[:, m] = truth[:, i]
            seen[m] = i + 1
        chosen[:, i] = last
        belief[:, i] = state
    np.testing.assert_allclose(belief[..., 4], 0.5, atol=1.0e-12, rtol=0)
    reverse = (belief > 0.5 + 1.0e-12) & ~table[None, :, :5]
    reverse[:, :, 2] = False
    return chosen, reverse, belief


def simulate():
    rng = np.random.Generator(np.random.PCG64(772801))
    table = schedule()
    cases = []
    for p in (0.30, 0.35, 0.40):
        law = laws(p)
        for change, initial in np.ndindex(2, 2):
            cause = initial ^ (change * (np.arange(64) >= 32))
            start = rng.integers(0, 4, 512)
            u = rng.random((512, 64))
            delta = (u[..., None] >= law[cause].cumsum(1)[None, :, :3]).sum(-1)
            truth = start[:, None] ^ np.bitwise_xor.accumulate(delta, axis=1)
            chosen, rev, belief = path(start, truth, p, table)
            # Only the explicitly privileged bound can read the cause.
            oracle = np.broadcast_to((cause == 0) & ~table[:, 5], truth.shape)
            pick = BITS[np.concatenate((chosen, chosen[:, :, :1]), axis=-1)]
            flips = np.concatenate((rev, oracle[..., None]), axis=-1)
            cases.append((p, cause, BITS[start], BITS[truth], pick, flips, belief))
    data = dict(
        zip(
            ("rate", "cause", "start", "truth", "pick", "reverse", "belief"),
            map(np.stack, zip(*cases, strict=True)),
            strict=True,
        )
    )
    return dict(
        **data,
        audit=table,
        probability=np.stack([intervals(p) for p in (0.30, 0.35, 0.40)]),
        methods=np.array(METHODS),
    )


def policy(d, items):
    responses = execute(items)
    np.testing.assert_array_equal(responses, d["runs"][:, :, 0])
    if (responses[..., 1] == responses[..., 2]).any():
        raise ValueError("Ambiguous probe")
    return dict(**simulate(), responses=responses)


def report():
    return {
        "run": 7728,
        "registration": REG,
        "sources": [PINS[7719]],
        "layout": "Rate, change flag, initial cause flattened. 512 paths, 64 ticks, six schedules. Belief of cause zero excludes the privileged bound. Probability by rate, interval, cause, XOR.",
    }, policy(io.load(src.DEST, PINS[7719]), src.factories())


if __name__ == "__main__":
    io.save(DEST, *report())
