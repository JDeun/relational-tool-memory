"""R7456. Freeze recheck policies under three alternative response mechanisms."""

import numpy as np
import rtm_repair_memoinfluence_policy as prior
import rtm_repair_memoinfluence_score as score
from rtm_repair_memorecheck_score import probabilities

io, PINS = prior.io, prior.PINS
REG = "8014bd9e75cead350de3e90d7bcb8be99a41954e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobounds-{label}.json"


DEST = file(7456, "policy")


def inputs():
    return io.load(prior.DEST, PINS[7453]), io.load(score.DEST, PINS[7454])


def scenarios(z, g, t, a, b, mass):
    index = g[None, :]
    read = z["read"].transpose(1, 3, 4, 0, 2, 5)
    ignore = z["ignore"].transpose(1, 3, 0, 2, 4)
    old = read[index, a, b]
    probe = ignore[index, b]
    w = score.allocate(abs(old - probe), z["sim"][index, a, b])[..., :3]
    sign = (1 - 2 * t)[..., None, None, None]
    keep = (1 + sign * old).mean(1) / 2
    rates = []
    for key in (t, 1 - t, b):
        change = (read[index, key, b] - old) * sign / 2
        gains = (w * change[..., None]).mean(1)
        values = np.concatenate((keep[..., None] + gains, keep[..., None]), axis=-1)
        rates.append(np.einsum("de,emkr->dmkr", mass, values.mean(2)))
    return np.stack(rates)


def freeze(z, y):
    t, x, b, mass = probabilities(z["env"])
    state = np.indices((8, 8, 8, 8)).reshape(4, -1).T
    law = mass[:, state].prod(-1)
    np.testing.assert_allclose(law.sum(1), 1.0, atol=1e-12, rtol=0)
    target = t[state]
    a = target ^ x[state]
    check = target ^ b[state]
    blocks = [scenarios(z, g, target, a, check, law) for g in z["groups"]]
    endpoint = np.stack(blocks, axis=2)
    board = y["rate"][..., [0, 1, 2, 4]]
    np.testing.assert_allclose(endpoint[0], board, rtol=0, atol=1e-12)
    return {
        "board": board,
        "endpoint": endpoint,
        "mix": np.array([[0, 0], [0.2, 0], [0, 0.5], [0.2, 0.5], [0.1, 0]]),
        "passed": z["passed"],
    }


def report():
    return {
        "run": 7456,
        "registration": REG,
        "sources": [PINS[n] for n in (7453, 7454)],
        "layout": "Truth, opposite or copied probe rule for the selected old input. Nine environments, eight groups, two models, internal or cosine, choice change, uniform, low similarity, keep. Error and copy mixture points.",
    }, freeze(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
