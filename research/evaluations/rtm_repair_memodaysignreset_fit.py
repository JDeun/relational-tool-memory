"""R9048. Compete between old, sign-shifted and freshly drawn relation structures."""

import numpy as np
import rtm_repair_memodaysignreset_data as data
import rtm_repair_memodaysignshift_direct as direct
from rtm_repair_memodaysignshift_fit import discover, evaluate, evidence


def restart(g, moves, winner, k, recent):
    # Within any hypothesis the likelihood is proportional to this uniform-prior fit.
    likelihood = direct.fit(g, recent, k)
    next_ids = moves[winner]
    weights = np.array(
        [0.5 * likelihood[winner], 0.25 * likelihood[next_ids].mean(), 0.25 / len(g)]
    )
    weights /= weights.sum()
    adjacent = np.average(g[next_ids], axis=0, weights=likelihood[next_ids])
    fresh = np.einsum("i,ijk->jk", likelihood, g)
    mat = weights[0] * g[winner] + weights[1] * adjacent + weights[2] * fresh
    return weights, mat


def fit(obs):
    g = direct.graphs()
    moves = direct.transition(g)
    post = np.empty((4, 48, 3))
    mat = np.empty((4, 48, 6, 8, 8))
    changed = np.empty((4, 48))
    for j in range(48):
        old = evidence(*(obs[key][j] for key in ("d", "a", "y")))
        winner, k = discover(g, old)
        for r in range(4):
            d, a, y = (obs["new_" + key][r, j] for key in ("d", "a", "y"))
            ev = evidence(d, a, y)
            base, _ = evaluate(g, moves, old, ev, winner, k, r)
            p, m = restart(g, moves, winner, k, ev)
            post[r, j] = p
            mat[r, j] = np.stack([m, *base[[0, 3, 2, 5, 1]]])
            altered = y.copy()
            altered[0, 0] ^= 1
            _, alt = restart(g, moves, winner, k, evidence(d, a, altered))
            changed[r, j] = np.max(np.abs(alt - m))
            altered[0, 0] ^= 1
            fixed = restart(g, moves, winner, k, evidence(d, a, altered))
            for u, v in zip((p, m), fixed, strict=True):
                np.testing.assert_array_equal(u, v)
    return {"matrix": mat, "hypothesis": post, "changed": changed}


def report():
    return {
        "run": 9048,
        "registration": data.REG,
        "sources": [data.PINS[9047]],
        "arms": data.ARMS,
        "layout": "Three normalized hypothesis probabilities before fresh test. Prior masses 1/2, 1/4 and 1/4. Twelve-fold signed entries remain observational estimates.",
    }, fit({k: v for k, v in data.read(9047).items() if not k.startswith("test_")})


if __name__ == "__main__":
    data.io.save(data.file(9048, "fit"), *report())
