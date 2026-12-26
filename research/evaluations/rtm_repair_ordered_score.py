"""R6452. Evaluate frozen decisions under independent two-source uncertainty."""

import numpy as np
import rtm_repair_ordered_policy as policy

io = policy.io
PINS = policy.PINS
data = policy.data
sample = policy.sample
DEST = data.file(6452, "score")
FREEZE = "f15f8b6e9ec07db8c7f8ef59ec1a8482d6be892a"


def keys(a):
    table = {}
    for f, group in enumerate(data.language.PAIRS):
        for j, pair in enumerate(group):
            for k, note in enumerate(pair):
                prompts = data.base.notice.prompts(f, note, data.base.tools)
                row = data.prior_data.replace(
                    np.array(prompts), data.base.dev.ASK, data.prior_data.EARLY
                )
                table[tuple(row)] = (f, j, k)
    if len(table) != 48 or set(map(tuple, a["current"])) != set(table):
        raise ValueError("Ticket key mismatch")
    f, j, t = np.array([table[tuple(row)] for row in a["current"]]).T
    np.testing.assert_array_equal(f, a["family"])
    np.testing.assert_array_equal(
        data.prior_data.replace(
            a["defer"], data.prior_data.LATE, data.prior_data.EARLY
        ),
        a["current"],
    )
    return t, j % 2, np.argsort(f * 8 + j * 2 + t).reshape(24, 2)


def conditional(dist, ix):
    groups = np.arange(2)[:, None, None, None]
    m = dist["mass"][groups, ix]
    if m.min() <= 0:
        raise ValueError("Unreachable history pair")
    c = dist["delta"][groups, ix] / m
    if abs(c).max() > 1 + 1e-12:
        raise ArithmeticError("Invalid posterior")
    return c


def scores(choices, topic, c):
    # The latent direction of source 1 is reversed in the target reward table.
    edge = np.where(topic[:, None, None, None] == 0, c[..., 0], -c[..., 1])
    by_ticket = 0.61375 + 0.21375 * np.einsum(
        "...tgnv,tgnv->...tg", choices, edge
    ) / np.prod(edge.shape[-2:])
    by_draw = 0.61375 + 0.21375 * np.einsum("...tgnv,tgnv->...gn", choices, edge) / (
        len(topic) * edge.shape[-1]
    )
    rate = by_ticket.mean(-2)
    np.testing.assert_allclose(rate, by_draw.mean(-1), atol=1e-12, rtol=0)
    return rate, by_ticket, by_draw


def gates(rate):
    baseline = np.stack(
        [rate[:, :, 1], rate[:, :, policy.EXT].max(2), rate[:, :, policy.MATCH].max(2)],
        -1,
    )
    margin = rate[:, :, 0, :, None] - baseline
    gate = margin >= np.array([0.03, 0.01, 0.01]) - 1e-12
    return {
        "baseline": baseline,
        "margin": margin,
        "gate": gate,
        "adopt": np.array(gate.all()),
        "winners": np.stack(
            [rate[:, :, s].argmax(2) + s.start for s in (policy.EXT, policy.MATCH)], -1
        ),
    }


def inputs():
    a = io.load(data.DEST, PINS[6445])
    z = io.load(sample.DEST, PINS[6448])
    p = io.load(policy.DEST, PINS[6451])
    dist = io.load(sample.source.DEST, PINS[6441])
    return (
        a,
        z,
        p["choice"].reshape(*p["choice"].shape[:-1], 2, 512, 4),
        conditional(dist, z["eval"]),
    )


def report():
    a, _, choices, c = inputs()
    topic, lang, pairs = keys(a)
    rate, tickets, draws = scores(choices, topic, c)
    np.testing.assert_allclose(rate[:, :, 1], 0.61375, rtol=0, atol=1e-12)
    return {
        "run": 6452,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6441, 6445, 6448, 6451)],
        "heads": policy.HEADS,
        "layout": "Expected joint success by model, seed, reader and population group. Ticket scores insert ticket before group. Draw scores retain paired sign variations together. Comparators use inactive, maximum external and maximum fixed input in each group.",
    }, {
        "topic": topic,
        "language": lang,
        "pairs": pairs,
        "rate": rate,
        "tickets": tickets,
        "draws": draws,
        **gates(rate),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
