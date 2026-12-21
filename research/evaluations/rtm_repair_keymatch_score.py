"""R6820. Map sealed model choices to the matched reward tables."""

import json

import numpy as np
import rtm_repair_keymatch_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6820, "score")
COMMIT = "d19a46d14d15f7b6ffc6699704bf0383be1e4903"
LOCKS = (
    "cee5c52abc4a073ccd4fac1752e79d85ed7c9d62fa2800859a71fc166ed96da3",
    "39019731b01893820fc0506e3f506812f9ecfdab94263a55c0d1a95ae80994a7",
)


def target(data):
    import rtm_repair_outcome_stream as old
    from rtm_repair_centered_traces import reconstruct
    from rtm_repair_keymatch_en import EN
    from rtm_repair_keymatch_ko import KO

    names = ("networkx", "markdown_it", "click", "attrs", "pygments", "sympy")
    lookup = {}
    for i, text in enumerate(data["prompt"][::2]):
        body = text.split("\n")[0]
        if body in lookup or body != data["prompt"][2 * i + 1].split("\n")[0]:
            raise ValueError("Unmatched displays")
        lookup[body] = i
    pairs = np.empty((6, 2, 2, 2), int)
    for a, b, c, d in np.ndindex(pairs.shape):
        pairs[a, b, c, d] = lookup[names[a] + " update. " + (EN, KO)[b][a][c][d]]
    order = np.random.default_rng(src.SEEDS[0]).permutation(48)
    np.testing.assert_array_equal(pairs.ravel()[order], np.arange(48))
    priority = order % 2
    dist = io.load(old.sim.mass.DEST, PINS[6441])
    v = io.load(old.sim.mass.previous.score.channel.DEST, PINS[6412])
    env = old.sim.simulate(dist, v["reverse"], seed=src.SEEDS[1])
    weight = reconstruct(data["selected"], data["reply"])
    edge = np.empty((48, 2, 16))
    for g, k in np.ndindex(2, 16):
        t = data["time"][g, k]
        np.testing.assert_array_equal(env["ticket"][g, k, t], np.arange(48))
        if (t // 48 != t[0] // 48).any():
            raise ValueError("Different rounds in a single path")
        ids = env["clean"][g, k, t, priority]
        delta = dist["delta"][g, ids]
        mass = dist["mass"][g, ids]
        edge[:, g, k] = (1 - 2 * priority) * delta / mass
        for d, idx in enumerate((2, 4)):
            parts = v["part"][env["observed"][idx, g, k, t]]
            expected = parts * weight[d, g, k, t, :, None]
            np.testing.assert_allclose(
                expected, data["history"][:, d, g, k], atol=1e-12, rtol=0
            )
    return pairs, edge


def grade(margin, edge):
    if (
        margin.shape != (2, len(src.ARMS), 48, 2, 2, 16)
        or edge.shape != (48, 2, 16)
        or not np.isfinite(margin).all()
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + 1e-12
    ):
        raise ValueError("Unrecognized reward or margin")
    choice = (margin > 1e-12).astype(np.int8) - (margin < -1e-12)
    path = 0.61375 + 0.21375 * choice * edge[None, None, :, None]
    return choice, path


def report():
    rows = []
    for j, name in enumerate(src.MODELS):
        ff = src.file(6818 + j, name)
        u = io.load(ff, LOCKS[j])
        meta = json.loads(ff.read_text())
        if (
            PINS[6818 + j] != LOCKS[j]
            or meta["sources"] != [PINS[6774 + j], PINS[6817]]
            or tuple(meta["arms"]) != src.ARMS
            or meta["registration"] != REG
        ):
            raise ValueError("Unexpected locked model input")
        rows.append(u)
    public = io.load(src.DEST, PINS[6817])
    fresh = src.prepare()
    if set(public) != set(fresh):
        raise ValueError("Unexpected published fields")
    for k, v in public.items():
        np.testing.assert_array_equal(v, fresh[k])
    pairs, edge = target(public)
    choice, path = grade(np.stack([a["margin"] for a in rows]), edge)
    return {
        "run": 6820,
        "registration": REG,
        "sources": [PINS[n] for n in (*src.SOURCES, 6817, 6818, 6819)],
        "freeze": LOCKS,
        "commit": COMMIT,
        "arms": src.ARMS,
        "models": src.MODELS,
        "layout": "Pair lookup by tool, language, mention order and true priority. Edge by ticket, population and path. Signed choice and expected utility by model, reader, ticket, damage, population and path.",
    }, {"pairs": pairs, "choice": choice, "edge": edge, "path": path}


if __name__ == "__main__":
    io.save(DEST, *report())
