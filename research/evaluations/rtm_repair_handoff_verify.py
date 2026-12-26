"""R6786. Independently reconstruct episode boundaries, queries and service scores."""

import numpy as np
import rtm_repair_handoff_data as src
import rtm_repair_mixtrust_verify as prior
import rtm_repair_switchboard_verify as purchase

io, PINS = src.io, src.PINS
DEST = src.file(6786, "verify")
EQUAL = np.testing.assert_array_equal
ORDERS = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1], [1, 0, 1, 0]])
TOL = 1e-12


def replay(prob, like):
    """Propagate both masses before each purchase, without a log-odds recursion."""
    if (
        like.ndim != 6
        or like.shape[:3] != (4, 2, 2)
        or not like.size
        or prob.shape != (*like.shape, 2, 4)
        or not ((like > 0) & (like < 1)).all()
        or not np.isfinite(prob).all()
        or prob.min() < -TOL
    ):
        raise ValueError("Expected four jobs with two experts and two scenarios")
    np.testing.assert_allclose(prob.sum(-1), 1, rtol=0, atol=TOL)
    weight = np.empty((4, 4, 4, *like.shape[3:]))
    choice = np.empty((*weight.shape, 2), np.int8)
    # Keep an independent exponent per expert. A very weak expert can recover
    # even if its normalized weight temporarily rounds to zero.
    mass = np.full((4, 2, 4, *like.shape[3:5]), 0.5)
    mass[3, 0] = 0.7
    mass[3, 1] = 0.3
    fraction, power = np.frexp(mass)
    for episode, sequence in enumerate(ORDERS.T):
        if episode:
            mass[0] = 0.5 * mass[0] + 0.25
            mass[2] = 0.5
            for method in (0, 2):
                fraction[method], power[method] = np.frexp(mass[method])
        evidence = like[episode][:, sequence]
        chances = prob[episode][:, sequence]
        for t in range(like.shape[-1]):
            weight[:, :, episode, ..., t] = mass[:, 0]
            p = (mass[..., None, None] * chances[..., t, :, :]).sum(1)
            choice[:, :, episode, ..., t, :] = (
                p.max(-1, keepdims=True) - p <= TOL
            ).argmax(-1)
            fraction[:3], shift = np.frexp(fraction[:3] * evidence[..., t])
            power[:3] += shift
            both = np.ldexp(fraction[:3], power[:3] - power[:3].max(1, keepdims=True))
            mass[:3] = both / both.sum(1, keepdims=True)
    return weight, choice


def receipts(w, flip, reply, raw, stress):
    """Verify one episode's adaptive purchases and recover the unperturbed codes."""
    routes = prior._routes(w, stress)[[1, 4]]
    x, v, fresh, book = (w[k] for k in ("seen", "variant", "fresh", "book"))
    if (
        x.shape != (6, 12, 96, 4)
        or fresh.shape != x.shape
        or not np.isin([x, fresh], (0, 1)).all()
        or v.shape != x.shape[:-1]
        or not np.isin(v, range(4)).all()
        or book.shape != (6, 4, 4, 2)
        or book.dtype.kind != "U"
        or (book[..., 0] == book[..., 1]).any()
        or flip.shape != (2, 6, 12, 96)
        or not np.isin(flip, range(-1, 4)).all()
        or reply.shape != flip.shape
        or raw.shape != flip.shape
    ):
        raise ValueError("Invalid source or paid responses")
    EQUAL(x, w["source"])
    family = np.arange(6)[:, None, None]
    EQUAL(w["pastRaw"], book[family[..., None], v[..., None], [0, 1, 0, 1], x])
    outputs = np.where(
        routes == 4, fresh, np.take_along_axis(x[None], routes.clip(max=3), -1)
    )
    options = book[family, v, 2 + np.arange(96) % 2]
    bit = raw == options[..., 1]
    EQUAL(~bit, raw == options[..., 0])
    EQUAL(bit, reply)
    state = np.broadcast_to(purchase.PRIOR, (*flip.shape[:-1], 25))
    for t in range(96):
        cell, row = t % 4, x[..., t, :]
        query = purchase._choose(row, state, cell)[2]
        EQUAL(query, flip[..., t])
        EQUAL(bit[..., t], outputs[..., t, cell] ^ (query == routes[..., t, cell]))
        source = purchase.MAPS[:, cell]
        sent = row[..., source] ^ (query[..., None] == source)
        updated = state.copy()
        updated[..., :-1] *= np.where(sent == bit[..., t, None], 0.99, 0.01)
        updated[..., -1] *= 0.5
        state = (31 * updated / updated.sum(-1, keepdims=True) + purchase.PRIOR) / 32
    return bit.astype(np.int8), 2 * outputs[..., ::2] + outputs[..., 1::2]


def check(w, u, z, stress):
    """Audit a panel. Hold the interventions fixed through transcription errors."""
    prob, like, keys, paid = [], [], [], []
    for ep in range(4):
        job = {k: v[ep] for k, v in w.items()}
        flip = u["flip"][ep]
        reply, key = receipts(job, flip, u["reply"][ep], u["raw"][ep], stress)
        catalog = z["catalog"][ep]
        if (
            catalog.shape != (6, 4, 4)
            or catalog.dtype.kind != "U"
            or any(len(set(row)) != 4 for row in catalog.reshape(-1, 4))
        ):
            raise ValueError("Ambiguous target strings")
        EQUAL(z["key"][ep], key)
        family = np.arange(6)[:, None, None, None]
        EQUAL(z["target"][ep], catalog[family, job["variant"][..., None], key])
        paid.append((reply >= 0).sum(-1))
        keys.append(key)
        p, l = prior.experts(job["seen"], flip, reply)
        prob.append(p)
        like.append(l)
        if ep == 1:
            bad = reply.copy()
            bad[..., 42] ^= 1
            bad_prob, bad_like = prior.experts(job["seen"], flip, bad)

    weight, choice = replay(np.stack(prob), np.stack(like))
    prob[1], like[1] = bad_prob, bad_like
    wrong, bad_choice = replay(np.stack(prob), np.stack(like))
    EQUAL(u["fixedWeight"], u["weight"])
    EQUAL(u["fixedChoice"], u["choice"])
    EQUAL(u["restored"], np.ones(4, bool))
    EQUAL(u["weight"][:, :, 0], u["badWeight"][:, :, 0])
    EQUAL(u["weight"][:, :, 1, ..., :43], u["badWeight"][:, :, 1, ..., :43])
    EQUAL(choice[:, :, 0], bad_choice[:, :, 0])
    EQUAL(choice[:, :, 1, ..., :43, :], bad_choice[:, :, 1, ..., :43, :])
    # First job is retained for verification. Only the decision step excludes it.
    expected = np.stack(keys)[np.arange(4), ORDERS]
    for name, field, pred in (
        ("exact", "choice", choice),
        ("bad", "badChoice", bad_choice),
        ("fixed", "fixedChoice", choice),
    ):
        EQUAL(u[field], pred)
        if z[name].dtype.kind != "b":
            raise ValueError("Expected exact-match indicators")
        EQUAL(z[name], pred == expected)
    return {
        "weightError": prior._error(weight, u["weight"]).max(-1),
        "badWeightError": prior._error(wrong, u["badWeight"]).max(-1),
        "paid": np.stack(paid),
        "changed": (choice != bad_choice).sum((-1, -2)),
    }


def report():
    if src.READERS != ("half", "carry", "reset", "fixed") or src.ORDERS != (
        "GGGG",
        "LLLL",
        "GLGL",
        "LGLG",
    ):
        raise ValueError("Changed order of tasks or methods")
    w, u, z = [
        io.load(src.file(n, label), PINS[n])
        for n, label in ((6783, "data"), (6784, "predict"), (6785, "score"))
    ]
    if (
        w["seen"].shape != (2, 4, 6, 12, 96, 4)
        or len({row.tobytes() for panel in w["seen"] for row in panel}) != 8
        or u["restored"].shape != (2, 4)
        or u["restored"].dtype.kind != "b"
        or any(u[k].shape != (2, 4, 2, 6, 12, 96) for k in ("flip", "reply", "raw"))
        or z["catalog"].shape != (2, 4, 6, 4, 4)
        or any(z[k].shape != (2, 4, 2, 6, 12, 96, 2) for k in ("key", "target"))
    ):
        raise ValueError("Unexpected panel shapes or reused histories")
    checked = []
    for panel in range(2):
        a, b, c = ({k: v[panel] for k, v in obj.items()} for obj in (w, u, z))
        checked.append(check(a, b, c, bool(panel)))
    return {
        "run": 6786,
        "registration": src.REG,
        "freeze": PINS[6784],
        "sources": [PINS[n] for n in (6783, 6784, 6785)],
        "readers": src.READERS,
        "orders": src.ORDERS,
        "layout": (
            "Maximum pre-receipt weight discrepancies and changed service decisions by "
            "panel, reader, sequence, job, library and path. Paid counts by panel, job, "
            "G or L, library and path. Exact query, code, restoration and grade checks."
        ),
    }, {k: np.stack([v[k] for v in checked]) for k in checked[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
