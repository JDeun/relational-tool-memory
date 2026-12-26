"""R6832. Score frozen priorities and independently align tickets and time steps."""

import json

import numpy as np
import rtm_repair_contrast_data as src
import rtm_repair_replica_data as past

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "1953e9e837140e119eca5fdc9dfe4ec5b30892324c92c8533fb4639a8c86fb4a"
COMMIT = "a1988a361a3e7dc8c97a0c3e9fc8b1283ef463c4"
DEST = src.file(6832, "score")


def target(data):
    import rtm_repair_outcome_stream as old
    from rtm_repair_centered_traces import reconstruct
    from rtm_repair_contrast_en import EN
    from rtm_repair_contrast_ko import KO

    names = ("networkx", "markdown_it", "click", "attrs", "pygments", "sympy")
    lookup = {}
    for i, text in enumerate(data["prompt"][48:, 0, 0]):
        body = text.split("\n")[0]
        if body in lookup or any(
            t.split("\n")[0] != body for t in data["prompt"][48 + i].flat
        ):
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


def metrics(policy, pairs, edge, index, topic):
    priority = np.empty(48, int)
    priority[pairs] = np.arange(2)
    same = topic[index] == priority[:, None]
    np.testing.assert_array_equal(same.sum(1), np.full(48, 2))
    weights = np.concatenate(
        (policy["weight"], policy["outputWeight"][:, None]), axis=1
    )
    mass = (weights * same).sum(-1)
    probs = policy["probability"]
    distance = (probs - 0.5) * (1 - 2 * priority)
    hit = np.where(abs(distance) <= 1e-12, 0.5, (distance > 0).astype(float))
    signs = policy["choice"]
    if not np.isin(signs, (-1, 0, 1)).all():
        raise ValueError("Invalid actions")
    score = 0.61375 + 0.21375 * signs * edge[None, None, :, None]
    return {"pairs": pairs, "edge": edge, "mass": mass, "hit": hit, "path": score}


def report():
    f = src.file(6831, "policy")
    z = io.load(f, LOCK)
    if PINS[6831] != LOCK or json.loads(f.read_text())["sources"] != [
        PINS[n] for n in (6828, 6829, 6830)
    ]:
        raise ValueError("Mismatched prediction inputs")
    data = io.load(src.DEST, PINS[6828])
    fresh = src.prepare()
    if set(fresh) != set(data):
        raise ValueError("Missing fields")
    for k in data:
        np.testing.assert_array_equal(fresh[k], data[k])
    y = io.load(past.file(6596, "score"), PINS[6596])
    pairs, edge = target(data)
    return {
        "run": 6832,
        "registration": REG,
        "sources": [PINS[n] for n in (*src.SOURCES, 6596, 6828, 6831)],
        "freeze": LOCK,
        "commit": COMMIT,
        "models": src.MODELS,
        "readers": src.READERS,
        "layout": "Paired lookup by tool, language, mention order and priority. Expected recovery by model, reader, request, damage, group, path. Hit is priority classification with half credit on ties. Mass is the weight on matching priority for contrast, single, late, rotated and output retrieval.",
    }, metrics(z, pairs, edge, data["index"], y["topic"])


if __name__ == "__main__":
    io.save(DEST, *report())
