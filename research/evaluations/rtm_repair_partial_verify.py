"""R6763. Audit staggered changes, paid receipts, predictions and target strings."""

from itertools import product

import numpy as np
import rtm_repair_fanout_audit as fanout
import rtm_repair_partial_data as src
import rtm_repair_switchboard_verify as previous

io, PINS = src.io, src.PINS
DEST = src.file(6763, "verify")
ROUTES = np.asarray(list(product(range(5), repeat=4)))
INPUT = np.asarray(list(product(range(2), repeat=4)))
TOL = 1e-12
EQUAL = np.testing.assert_array_equal


def _prior():
    # A specified coordinate has 64 completions per input before excluding identity.
    marginal = np.full((4, 5), 64 * 0.115 / 255)
    np.fill_diagonal(marginal, 0.85 + 63 * 0.115 / 255)
    marginal[:, 4] = 0.035
    independent = marginal[np.arange(4), ROUTES].prod(-1)
    base = np.where((ROUTES < 4).all(-1), 0.115 / 255, 0.0)
    base[(ROUTES == np.arange(4)).all(-1)] = 0.85
    base[-1] = 0.035
    pi = (base + independent) / 2
    np.testing.assert_allclose(pi.sum(), 1, atol=1e-14, rtol=0)
    return pi, marginal, independent


def _codes():
    """Tabulate P(code | input, route), including every unknown-bit completion."""
    table = np.zeros((16, 625, 2, 4))
    for bits in INPUT:
        values = np.where(ROUTES == 4, bits, INPUT[:, ROUTES.clip(max=3)])
        code = 2 * values[..., ::2] + values[..., 1::2]
        table += (code[..., None] == np.arange(4)) / 16
    return table.reshape(16, 625, 8)


def _best(chance):
    return (chance.max(-1, keepdims=True) - chance <= TOL).argmax(-1)


def replay(seen, flip, reply):
    """Flat-state prediction and reset, with a separate five-way filter per factor."""
    if (
        seen.ndim != 4
        or seen.shape[-1] != 4
        or flip.shape[1:] != seen.shape[:-1]
        or flip.shape != reply.shape
        or not flip.size
        or not np.isin(seen, (0, 1)).all()
        or not np.isin(flip, (-1, 0, 1, 2, 3)).all()
        or not np.isin(reply, (0, 1)).all()
    ):
        raise ValueError("Invalid partial-reset receipts")
    pi, marginal, independent = _prior()
    table = _codes()
    worlds, f, paths, steps = flip.shape
    n = f * paths
    x = seen.reshape(n, steps, 4)
    inputs = x @ np.array([8, 4, 2, 1])
    change = flip.reshape(worlds, n, steps)
    answer = reply.reshape(worlds, n, steps)
    result = np.empty((3, worlds, n, steps, 2), np.int8)
    p = np.broadcast_to(
        np.stack([pi, pi, independent])[:, None, None], (3, worlds, n, 625)
    ).copy()
    factors = np.broadcast_to(marginal, (worlds, n, 4, 5)).copy()
    # For every destination, its five predecessors differ at only one digit.
    grouping = []
    for i, stride in enumerate((125, 25, 5, 1)):
        root = np.arange(625) - stride * ROUTES[:, i]
        keys, inverse = np.unique(root, return_inverse=True)
        grouping.append(
            (keys[:, None] + stride * np.arange(5), inverse, marginal[i, ROUTES[:, i]])
        )
    for t in range(steps):
        chance = np.einsum("rwns,nsc->rwnc", p, table[inputs[:, t]])
        result[..., t, :] = _best(chance.reshape(3, worlds, n, 2, 4))
        cell = t % 4
        adjusted = x[:, t] ^ (change[..., t, None] == np.arange(4))
        likelihood = np.full((worlds, n, 5), 0.5)
        likelihood[..., :4] = np.where(adjusted == answer[..., t, None], 0.99, 0.01)
        q = p[:2] * likelihood[..., ROUTES[:, cell]]
        q /= q.sum(-1, keepdims=True)
        p[1] = (31 * q[1] + pi) / 32
        p[0] = 59 * q[0] + pi
        for idx, restore, source_prob in grouping:
            keep_three = np.take(q[0], idx, axis=-1).sum(-1)
            p[0] += np.take(keep_three, restore, axis=-1) * source_prob
        p[0] /= 64
        # With an independent starting law the single observation updates only
        # its own factor. Restart the four marginals, then rebuild their product.
        factors[..., cell, :] *= likelihood
        factors[..., cell, :] /= factors[..., cell, :].sum(-1, keepdims=True)
        factors = (31 * factors + marginal) / 32
        p[2].fill(1.0)
        for j in range(4):
            p[2] *= np.take(factors[..., j, :], ROUTES[:, j], axis=-1)
    np.testing.assert_allclose(p.sum(-1), 1, atol=TOL, rtol=0)
    return result.reshape(3, worlds, f, paths, steps, 2), p.reshape(
        3, worlds, f, paths, 625
    )


def _routes(w):
    events = w["events"]
    if (
        events.shape != (6, 12, 4)
        or not np.isin(events - [16, 35, 54, 73], np.arange(4)).all()
    ):
        raise ValueError("Invalid transition times")
    routes = np.broadcast_to(np.arange(4), (5, 6, 12, 96, 4)).copy()
    for f, path in np.ndindex(6, 12):
        i, j, target = (int(w[k][f, path]) for k in ("first", "second", "newInput"))
        if (
            not all(z in range(4) for z in (i, j, target))
            or i // 2 == j // 2
            or target == j
        ):
            raise ValueError("Invalid overlapping changes")
        a, b, c, d = events[f, path]
        routes[1, f, path, a:d] = (2, 3, 0, 1)
        routes[2, f, path, a:d] = 4
        routes[3:, f, path, a:c, i] = 4
        routes[4, f, path, b:d, j] = target
    EQUAL(w["route"], routes)
    return routes


def _receipts(w, u):
    seen, variant, fresh, book = (w[k] for k in ("seen", "variant", "fresh", "book"))
    EQUAL(seen, w["source"])
    if (
        seen.shape != (6, 12, 96, 4)
        or fresh.shape != seen.shape
        or variant.shape != seen.shape[:-1]
        or book.shape != (6, 4, 4, 2)
        or book.dtype.kind != "U"
        or (book[..., 0] == book[..., 1]).any()
        or not np.isin(fresh, (0, 1)).all()
        or not np.isin(seen, (0, 1)).all()
        or not np.isin(variant, np.arange(4)).all()
    ):
        raise ValueError("Invalid service observations")
    routes = _routes(w)
    family = np.arange(6)[:, None, None, None]
    EQUAL(w["pastRaw"], book[family, variant[..., None], np.arange(4) % 2, seen])
    output = np.where(
        routes == 4, fresh, np.take_along_axis(seen[None], routes.clip(max=3), -1)
    )
    cells = np.arange(96) % 4
    src_ix = np.take_along_axis(routes, cells[None, None, None, :, None], -1)[..., 0]
    baseline = np.take_along_axis(output, cells[None, None, None, :, None], -1)[..., 0]
    flip, reply = u["flip"], u["reply"]
    if flip.shape != previous.SHAPE or not np.isin(flip, [-1, 0, 1, 2, 3]).all():
        raise ValueError("Invalid intervention choices")
    expected = baseline ^ (src_ix == flip)
    EQUAL(u["raw"], book[family[..., 0], variant, 2 + cells % 2, expected])
    EQUAL(reply, expected)
    return 2 * output[..., ::2] + output[..., 1::2]


def _old(seen, u):
    """Verify the R6722 purchases and the independent comparator on their bits."""
    start = np.full((4, 5), 6 * 0.115 / 23)
    np.fill_diagonal(start, 0.85 + 5 * 0.115 / 23)
    start[:, 4] = 0.035
    independent = np.broadcast_to(start, (5, 6, 12, 4, 5)).copy()
    joint = np.broadcast_to(previous.PRIOR, (5, 6, 12, 25))
    for t in range(96):
        x = seen[..., t, :]
        cell = t % 4
        choice = previous._choose(x, joint, cell)
        EQUAL(u["flip"][..., t], choice)
        prob = (independent[..., :4] * x[..., None, :]).sum(-1) + independent[
            ..., 4
        ] / 2
        for j in (0, 1):
            a, b = prob[..., 2 * j], prob[..., 2 * j + 1]
            code = _best(
                np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], -1)
            )
            EQUAL(u["codes"][2, 1, ..., t, j], code)
        bit = u["reply"][2, ..., t]
        obs = x ^ (choice[2, ..., None] == np.arange(4))
        likelihood = np.where(bit[..., None] == obs, 0.99, 0.01)
        independent[..., cell, :4] *= likelihood
        independent[..., cell, 4] *= 0.5
        independent[..., cell, :] /= independent[..., cell, :].sum(-1, keepdims=True)
        independent = (31 * independent + start) / 32
        mass = joint.copy()
        mass[..., :24] *= likelihood[..., previous.MAPS[:, cell]]
        mass[..., 24] *= 0.5
        joint = (31 * mass / mass.sum(-1, keepdims=True) + previous.PRIOR) / 32


def check(w, u, z):
    key = _receipts(w, u)
    _old(w["seen"], u)
    EQUAL(key, z["key"])
    catalog = z["catalog"]
    if (
        catalog.shape != (6, 4, 4)
        or catalog.dtype.kind != "U"
        or any(len(set(row)) != 4 for row in catalog.reshape(-1, 4))
    ):
        raise ValueError("Ambiguous target vocabulary")
    family = np.arange(6)[:, None, None, None]
    EQUAL(z["target"], catalog[family, w["variant"][..., None], key])
    flip = u["flip"][2]
    reply = u["reply"][2]
    fanout.check(w["seen"], flip, reply, u["large"], fanout._priors())
    np.testing.assert_allclose(u["prior"], _prior()[0], rtol=0, atol=1e-14)
    codes, final = replay(w["seen"], flip, reply)
    EQUAL(codes, u["new"])
    EQUAL(codes, u["fixed"])
    np.testing.assert_allclose(u["last"], final, rtol=0, atol=TOL)
    corrupted = reply.copy()
    corrupted[..., 42] ^= 1
    bad, invalid = replay(w["seen"], flip, corrupted)
    EQUAL(bad, u["bad"])
    EQUAL(bad[..., :43, :], codes[..., :43, :])
    np.testing.assert_allclose(
        u["badDistance"], abs(invalid - final).sum(-1), rtol=0, atol=TOL
    )
    EQUAL(u["repairDistance"], np.zeros(final.shape[:-1]))
    EQUAL(u["restored"], True)
    readers = np.concatenate([codes, u["codes"][2, 1:2], u["large"]])
    EQUAL(z["exact"], readers == key)
    for name in ("bad", "fixed"):
        EQUAL(z[name], u[name] == key)
    return {
        "lastError": abs(final - u["last"]).max(-1),
        "paid": np.sum(reply >= 0, axis=-1),
        "changed": (codes != bad).sum((-1, -2)),
    }


def report():
    w = io.load(src.DEST, PINS[6760])
    u = io.load(src.file(6761, "predict"), PINS[6761])
    z = io.load(src.file(6762, "score"), PINS[6762])
    return {
        "run": 6763,
        "registration": src.REG,
        "freeze": PINS[6761],
        "sources": [PINS[n] for n in (6760, 6761, 6762)],
        "layout": (
            "Final-state maximum discrepancy and changed service counts by reader, "
            "environment, family and path. Paid receipts by environment, family and path. "
            "Exact checks of all purchases, strings, six readers and corrected decisions."
        ),
    }, check(w, u, z)


if __name__ == "__main__":
    io.save(DEST, *report())
