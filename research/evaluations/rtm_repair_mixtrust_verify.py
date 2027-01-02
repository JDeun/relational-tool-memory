"""R6770. Reconstruct pre-query experts, trust weights and exact service grades."""

from itertools import permutations, product

import numpy as np
import rtm_repair_fanout_audit as fanout
import rtm_repair_mixtrust_tune as src
import rtm_repair_partial_verify as earlier

io, PINS = src.io, src.PINS
DEST = src.file(6770, "verify")
EQUAL = np.testing.assert_array_equal
ROUTES = np.array(list(product(range(4), repeat=4)))
TOL = 1e-12


def _error(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing or invalid audit values")
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL)
    return abs(a - b)


def experts(seen, flip, reply):
    """Sum over route codes for the structured model and track four factors separately."""
    if (
        seen.ndim != 4
        or seen.shape[-1] != 4
        or flip.shape[1:] != seen.shape[:-1]
        or flip.shape != reply.shape
        or flip.size == 0
        or not np.isin(seen, (0, 1)).all()
        or not np.isin(flip, (-1, 0, 1, 2, 3)).all()
        or not np.isin(reply, (0, 1)).all()
    ):
        raise ValueError("Invalid bit stream")
    prior = fanout._priors()[1]
    marginal = earlier._prior()[1]
    joint = np.broadcast_to(prior, (*flip.shape[:-1], 257))
    factors = np.broadcast_to(marginal, (*flip.shape[:-1], 4, 5)).copy()
    x = np.asarray(list(product((0, 1), repeat=4)))
    bits = x[:, ROUTES]
    code = 2 * bits[..., ::2] + bits[..., 1::2]
    catalog = np.eye(4)[code]
    index = seen @ np.array([8, 4, 2, 1])
    prob = np.empty((2, *flip.shape, 2, 4))
    like = np.empty((2, *flip.shape))
    for t in range(flip.shape[-1]):
        # Unperturbed predictions use only the preceding receipts.
        values = catalog[index[..., t]]
        prob[0, ..., t, :, :] = (
            np.einsum("wfpj,fpjsc->wfpsc", joint[..., :256], values)
            + joint[..., 256, None, None] / 4
        )
        row = seen[..., t, :]
        one = (factors[..., :4] * row[..., None, :]).sum(-1) + factors[..., 4] / 2
        for k in range(4):
            a = one[..., ::2] if k & 2 else 1 - one[..., ::2]
            b = one[..., 1::2] if k & 1 else 1 - one[..., 1::2]
            prob[1, ..., t, :, k] = a * b

        # The selected diagnostic and bit affect the following request only.
        cell = t % 4
        sent = row ^ (flip[..., t, None] == np.arange(4))
        likelihood = np.full((*flip.shape[:-1], 5), 0.5)
        likelihood[..., :4] = np.where(sent == reply[..., t, None], 0.99, 0.01)
        observed = np.take(likelihood, np.r_[ROUTES[:, cell], 4], axis=-1)
        joint = joint * observed
        factors[..., cell, :] *= likelihood
        like[0, ..., t] = joint.sum(-1)
        like[1, ..., t] = factors[..., cell, :].sum(-1)
        joint = (31 * joint / like[0, ..., t, None] + prior) / 32
        factors[..., cell, :] /= like[1, ..., t, None]
        factors = (31 * factors + marginal) / 32
    np.testing.assert_allclose(prob.sum(-1), 1, rtol=0, atol=TOL)
    return prob, like


def mix(prob, like, fixed, reset):
    """Filter two latent expert weights, retaining both sides for normalization."""
    if (
        like.shape[0] != 2
        or prob.shape != (*like.shape, 2, 4)
        or not np.isfinite(like).all()
        or not np.isfinite(prob).all()
        or (like <= 0).any()
        or (like >= 1).any()
        or not 0 <= fixed <= 1
        or not 0 <= reset <= 1
    ):
        raise ValueError("Invalid expert or mixing parameters")
    mass = np.full(like.shape[:-1], 0.5)
    weight = np.empty((5, *like.shape[1:]))
    weight[1:] = np.array([fixed, 1, 0, 0.5]).reshape((4,) + (1,) * (like.ndim - 1))
    for t in range(like.shape[-1]):
        weight[0, ..., t] = mass[0]
        mass *= like[..., t]
        mass /= mass.sum(0, keepdims=True)
        mass = mass * (1 - reset) + reset / 2
    choice = np.empty((*weight.shape, 2), dtype=np.int8)
    for j, w in enumerate(weight):
        p = w[..., None, None] * prob[0] + (1 - w[..., None, None]) * prob[1]
        choice[j] = (p.max(-1, keepdims=True) - p <= TOL).argmax(-1)
    return weight, choice


def _routes(w, stress):
    events = w["events"]
    if (
        events.shape != (6, 12, 4)
        or not np.isin(events - [16, 35, 54, 73], np.arange(4)).all()
    ):
        raise ValueError("Invalid transition times")
    first, second = w["first"], w["second"]
    if not (
        np.isin([first, second], np.arange(4)).all()
        and (first // 2 != second // 2).all()
    ):
        raise ValueError("Expected distinct services")
    pool = {
        p
        for p in permutations(range(4))
        if any(i % 2 != j % 2 for i, j in enumerate(p))
    }
    routes = np.broadcast_to(np.arange(4), (5, 6, 12, 96, 4)).copy()
    for f, path in np.ndindex(6, 12):
        a, b, c, d = events[f, path]
        i, j = first[f, path], second[f, path]
        swap = tuple(w["route"][1, f, path, a])
        new = int(w["newInput"][f, path])
        if swap not in (pool if stress else {(2, 3, 0, 1)}):
            raise ValueError("Invalid service exchange")
        if new not in range(4) or new == j or (stress and new % 2 == j % 2):
            raise ValueError("Invalid overlapping remap")
        routes[1, f, path, a:d] = swap
        routes[2, f, path, a:d] = 4
        routes[3:, f, path, a:c, i] = 4
        routes[4, f, path, b:d, j] = new
    EQUAL(w["route"], routes)
    return routes


def receipts(w, u, stress):
    routes = _routes(w, stress)
    x, v, fresh, book = (w[k] for k in ("seen", "variant", "fresh", "book"))
    if (
        x.shape != (6, 12, 96, 4)
        or v.shape != x.shape[:-1]
        or fresh.shape != x.shape
        or book.shape != (6, 4, 4, 2)
        or book.dtype.kind != "U"
        or (book[..., 0] == book[..., 1]).any()
        or not np.isin([x, fresh], [0, 1]).all()
        or not np.isin(v, np.arange(4)).all()
        or u["flip"].shape != (3, 5, 6, 12, 96)
        or not np.isin(u["flip"], [-1, 0, 1, 2, 3]).all()
    ):
        raise ValueError("Invalid paired observations")
    EQUAL(x, w["source"])
    family = np.arange(6)[:, None, None]
    EQUAL(w["pastRaw"], book[family[..., None], v[..., None], [0, 1, 0, 1], x])
    outputs = np.where(
        routes == 4, fresh, np.take_along_axis(x[None], routes.clip(max=3), -1)
    )
    # Decode independently of the private route. Audit its implied answer separately.
    stage = 2 + np.arange(96) % 2
    answers = book[family, v, stage]
    decoded = u["raw"] == answers[..., 1]
    EQUAL(u["raw"] == answers[..., 0], ~decoded)
    EQUAL(u["reply"], decoded)
    for j in range(4):
        sl = slice(j, None, 4)
        changed = u["flip"][..., sl] == routes[..., sl, j]
        EQUAL(decoded[..., sl], changed ^ outputs[..., sl, j])
    earlier._old(x, u)
    return decoded[2].astype(np.int8), 2 * outputs[..., ::2] + outputs[..., 1::2]


def check(w, u, z, fixed, reset, stress):
    reply, key = receipts(w, u, stress)
    flip = u["flip"][2]
    # An erroneous transcript must not change the acquisition decisions or bits.
    bad = reply.copy()
    bad[..., 42] ^= 1
    bad_weight, bad_choice = mix(*experts(w["seen"], flip, bad), fixed, reset)
    EQUAL(u["badChoice"], bad_choice)
    corrupt_error = _error(bad_weight, u["badWeight"])
    prob, like = experts(w["seen"], flip, reply)
    prob_error = _error(prob, u["prob"])
    like_error = _error(like, u["like"])
    weight, choice = mix(prob, like, fixed, reset)
    weight_error = _error(weight, u["weight"])
    EQUAL(choice, u["choice"])
    EQUAL(u["fixedWeight"], u["weight"])
    EQUAL(u["fixedChoice"], choice)
    EQUAL(u["restored"], True)
    EQUAL(u["weight"][..., :43], u["badWeight"][..., :43])
    EQUAL(choice[..., :43, :], bad_choice[..., :43, :])

    EQUAL(z["key"], key)
    catalog = z["catalog"]
    if (
        catalog.shape != (6, 4, 4)
        or catalog.dtype.kind != "U"
        or any(len(set(row)) != 4 for row in catalog.reshape(-1, 4))
    ):
        raise ValueError("Ambiguous target strings")
    family = np.arange(6)[:, None, None, None]
    variant = w["variant"][..., None]
    EQUAL(z["target"], catalog[family, variant, key])
    EQUAL(z["exact"], choice == key)
    return {
        "probError": prob_error.max(axis=(-1, -2, -3)),
        "likeError": like_error.max(-1),
        "weightError": weight_error.max(-1),
        "badWeightError": corrupt_error.max(-1),
        "paid": (reply >= 0).sum(-1),
    }


def report():
    tuning = io.load(src.file(6766, "tune"), PINS[6766])
    fixed, reset = float(tuning["fixed"]), float(tuning["reset"])
    if min(abs(np.arange(11) / 10 - fixed)) > 1e-14 or reset not in (
        0,
        1 / 64,
        1 / 16,
        1 / 4,
    ):
        raise ValueError("Off-grid tuning parameters")
    panels = [
        io.load(src.file(n, name), PINS[n])
        for n, name in ((6767, "data"), (6768, "predict"), (6769, "score"))
    ]
    result = []
    for j in range(2):
        w, u, z = ({k: v[j] for k, v in table.items()} for table in panels)
        result.append(check(w, u, z, fixed, reset, bool(j)))
    return {
        "run": 6770,
        "registration": src.REG,
        "freeze": PINS[6768],
        "sources": [PINS[n] for n in range(6766, 6770)],
        "layout": (
            "Panel, expert or mixture, environment, family, path. Maximum "
            "errors over time and service codes. Paid receipts omit reader. "
            "All predicted codes, restored weights and exact grades checked."
        ),
    }, {k: np.stack([row[k] for row in result]) for k in result[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
