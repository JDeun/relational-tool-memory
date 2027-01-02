"""R6807. Same budgets, new streams and only public forecasts in the policy archive."""

import numpy as np
import rtm_repair_cautious_data as source
import rtm_repair_outcome_past as src
import rtm_repair_replica_data as replica
import rtm_repair_tied_stream as sim
from rtm_repair_drift_belief import filter_trace
from rtm_repair_drift_score import edge as utility

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6807, "stream")
SEEDS = (680602, 680603, 680604, 680605)
PAST = "f6e1e0508b38df481df08fce5443f7f03fd20cec"
PIN = "010ff04c19a4edd3fe3acca3650502bd35d8a74e440d0137204cce3fc32f8ee6"
SOURCES = (6412, 6441, 6546, 6566, 6596, 6777, 6778, 6806)


def display(ticket, pairs, partial):
    if (
        pairs.shape != (24, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
        or partial.shape != (*ticket.shape[:2], 24)
        or (partial.sum(-1) != 12).any()
    ):
        raise ValueError("Missing paired requests")
    opposite = np.empty(48, int)
    opposite[pairs] = pairs[:, ::-1]
    group = np.empty(48, int)
    group[pairs] = np.arange(24)[:, None]
    other = opposite[ticket]
    block = (np.arange(720) >= 240) & (np.arange(720) < 480)
    chosen = np.take_along_axis(partial, group[ticket], axis=-1)
    return np.stack(
        (
            ticket,
            other,
            np.where(block, other, ticket),
            np.where(block & chosen, other, ticket),
        )
    )


def inspect(w, parts):
    # Randomized source purchases are fixed across all readers and both models.
    s = np.where(w["offered"], w["coin"], -1)
    r = np.take_along_axis(w["damage"][[2, 4]], s.clip(0)[None, ..., None], axis=-1)[
        ..., 0
    ]
    s = np.broadcast_to(s, r.shape)
    r = np.where(s < 0, -1, r).astype(np.int8)
    np.testing.assert_array_equal((s >= 0).sum(-1), np.full((2, 2, 16), 360))
    p = filter_trace(s, r)
    signal = parts[w["observed"][[2, 4]]].sum(-1)
    strength = np.where(s[..., None] == np.arange(2), r[..., None], p)
    x, y = np.moveaxis(signal * (1 - 2 * strength), -1, 0)
    return {"selected": s, "reply": r, "x": x, "y": y}


def generate():
    dist = io.load(sim.mass.DEST, PINS[6441])
    v = io.load(sim.mass.previous.score.channel.DEST, PINS[6412])
    ref = io.load(replica.file(6596, "score"), PINS[6596])
    topic = ref["topic"].astype(int)
    pairs = ref["pairs"]
    np.testing.assert_array_equal(topic[pairs].sum(1), np.ones(24))
    focus = np.stack(
        [
            io.load(source.file(6777 + j, "apply-" + name), PINS[6777 + j])["features"][
                2, 0, :, 0, 4
            ].astype(float)
            for j, name in enumerate(src.old.MODELS)
        ]
    )
    q = (1 + np.tanh(focus / 2)) / 2
    mask = (
        np.argsort(
            np.random.default_rng(SEEDS[2]).random((2, 2, 16, 24)), axis=-1
        ).argsort(-1)
        < 12
    )
    rng = np.random.default_rng(SEEDS[3])
    records, private = [], []
    for i in range(2):
        w = sim.simulate(dist, v["reverse"], seed=SEEDS[i])
        request = display(w["ticket"], pairs, mask[i])
        edge = np.stack([utility(dist, w["clean"], topic[u]) for u in request])
        action = rng.choice(np.array([-1, 1], np.int8), size=w["ticket"].shape)
        bit = (rng.random(action.shape) < 0.61375 + 0.21375 * action * edge).astype(
            np.int8
        )
        records.append(
            {
                "ticket": w["ticket"],
                "q": q[:, request],
                "action": action,
                "bit": bit,
                **inspect(w, v["part"]),
            }
        )
        private.append(edge)
    return {k: np.stack([r[k] for r in records]) for k in records[0]}, np.stack(private)


def report():
    if PINS[6806] != PIN:
        raise ValueError("Historical belief not frozen")
    public, _ = generate()
    return {
        "run": 6807,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "seeds": SEEDS,
        "commit": PAST,
        "freeze": PIN,
        "scenarios": src.SCENARIOS,
        "layout": "Ticket and logged action by panel, population, trajectory and request. Bit adds scenario after panel. Query q adds model and scenario after panel. Signed evidence x, y, check selection and response add damage schedule after panel. The outcome bit cannot affect the current action. No displayed ticket key, damage truth, priority label or utility curve is saved.",
    }, public


if __name__ == "__main__":
    io.save(DEST, *report())
