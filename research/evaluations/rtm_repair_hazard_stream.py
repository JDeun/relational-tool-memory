"""R6812. Paired outcomes with variable prompt wording and undisclosed change points."""

import numpy as np
import rtm_repair_outcome_stream as old

io, PINS = old.io, old.PINS
REG = "2d3880fd4315b450ae6543a0669b221d2c055132"
READERS = (
    "learned",
    "static",
    "h0",
    "h1024",
    "h256",
    "h64",
    "past",
    "prompt",
    "noInverse",
    "perRequest",
    "cue",
    "repeat",
)
SCENARIOS = ("A", "B", "C", "D", "E")
HAZARDS = (0.0, 1 / 1024, 1 / 256, 1 / 64)
TIME = 313
SEEDS = (681201, 681202, 681203, 681204, 681205)
SOURCES = (*old.SOURCES, 6811)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-hazard-{label}.json"


DEST = file(6812, "stream")


def schedule():
    rng = np.random.default_rng(SEEDS[2])
    shape = (2, 2, 16)
    start = rng.integers(151, 280, size=shape)
    stop = rng.integers(441, 570, size=shape)
    partial = np.argsort(rng.random((*shape, 24)), axis=-1).argsort(-1) < 12
    return start, stop, partial


def scenarios(ticket, pairs, start, stop, partial):
    if (
        pairs.shape != (24, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
        or ticket.shape[-1] != 720
        or ticket.shape[:-1] != start.shape
        or start.shape != stop.shape
        or np.any((start <= 0) | (stop >= 720) | (start >= stop))
        or partial.shape != (*start.shape, 24)
        or partial.dtype.kind != "b"
        or (partial.sum(-1) != 12).any()
    ):
        raise ValueError("Invalid paired episode schedule")
    opposite = np.empty(48, int)
    opposite[pairs] = pairs[:, ::-1]
    link = np.empty(48, int)
    link[pairs] = np.arange(24)[:, None]
    other = opposite[ticket]
    t = np.arange(720)
    block = (t >= start[..., None]) & (t < stop[..., None])
    half = np.take_along_axis(partial, link[ticket], axis=-1)
    switched = np.where(block, other, ticket)
    shown = np.stack(
        [ticket, other, switched, np.where(half, switched, ticket), ticket]
    )
    target = shown.copy()
    target[4] = switched
    return shown, target


def focus():
    f = np.stack(
        [
            io.load(old.source.file(6777 + j, "apply-" + name), PINS[6777 + j])[
                "features"
            ][:, 0, :, 0, 4].astype(float)
            for j, name in enumerate(old.src.old.MODELS)
        ]
    )
    if f.shape != (2, 8, 48) or not np.isfinite(f).all():
        raise ValueError("Wrong number of models, instructions or requests")
    return (1 + np.tanh(f / 2)) / 2


def generate():
    dist = io.load(old.sim.mass.DEST, PINS[6441])
    channel = io.load(old.sim.mass.previous.score.channel.DEST, PINS[6412])
    ref = io.load(old.replica.file(6596, "score"), PINS[6596])
    topic, pairs = ref["topic"].astype(int), ref["pairs"]
    np.testing.assert_array_equal(topic[pairs].sum(1), np.ones(24))
    start, stop, half = schedule()
    q = focus()
    style = np.random.default_rng(SEEDS[3]).integers(
        8, size=(2, 2, 16, 720), dtype=np.int8
    )
    rng = np.random.default_rng(SEEDS[4])
    records, private = [], []
    for i in range(2):
        w = old.sim.simulate(dist, channel["reverse"], seed=SEEDS[i])
        show, target = scenarios(w["ticket"], pairs, start[i], stop[i], half[i])
        edge = np.stack([old.utility(dist, w["clean"], topic[u]) for u in target])
        action = rng.choice(np.array([-1, 1], np.int8), size=w["ticket"].shape)
        bits = (rng.random(action.shape) < 0.61375 + 0.21375 * action * edge).astype(
            np.int8
        )
        records.append(
            {
                "ticket": w["ticket"],
                "style": style[i],
                "q": q[:, style[i], show],
                "action": action,
                "bit": bits,
                **old.inspect(w, channel["part"]),
            }
        )
        private.append(edge)
    public = {k: np.stack([r[k] for r in records]) for k in records[0]}
    np.testing.assert_array_equal(public["q"][:, :, 0], public["q"][:, :, 4])
    secret = {"start": start, "stop": stop, "partial": half, "edge": np.stack(private)}
    np.testing.assert_array_equal(secret["edge"][:, 2], secret["edge"][:, 4])
    return public, secret


def report():
    public, _ = generate()
    return {
        "run": 6812,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "seeds": SEEDS,
        "scenarios": SCENARIOS,
        "layout": "Original ticket, wording index and logged action by panel, population, path and time. q adds model and scenario after panel. Only the post-action bit varies by scenario without a matching change in q for E vs A. Checks and signed estimates add damage after panel. No true priorities, change times, exchange ids or clean utilities in the reader file.",
    }, public


if __name__ == "__main__":
    io.save(DEST, *report())
