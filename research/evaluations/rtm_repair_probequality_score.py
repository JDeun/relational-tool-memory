"""R6962. Account for the difference between identifying a world and acting on it."""

from math import comb

import numpy as np
import rtm_repair_probequality_law as src
import rtm_repair_probequality_policy as fixed

io, PINS = src.io, src.PINS
DEST = src.file(6962, "score")
LOCK = "ecb52cd763e7d1be8c9cb08fe952dcbd961eca1aa0159e11a1082b082c9275d4"
COMMIT = "89d2b82bc5fcb62b208de8954e1b3088efecdf9f"


def weights(counts, pattern):
    sizes = counts.sum(-1)
    mult = np.array(
        [
            comb(int(n), int(a)) * comb(int(n - a), int(b))
            for n, (a, b, _) in zip(sizes, counts, strict=True)
        ]
    )
    prob = fixed.likelihood(counts, pattern) * mult
    w = np.stack([prob * (sizes == m) for m in src.SIZES], axis=1)
    np.testing.assert_allclose(w.sum(-1), 1.0, atol=1e-13, rtol=0)
    return w


def integrate(law, policy, side):
    w = weights(policy["counts"], law["pattern"])
    post = policy["post"]
    select = np.einsum(
        "wsdh,dh->wsd", w, 0.5 + 0.5 * fixed.age.flip.read.vote(post - 0.5)
    )
    choices = policy["choice"]
    if (
        choices.shape != (2, 6, 1820, 2, 2, 2, 64, 2)
        or not np.isin(choices, [-1, 0, 1]).all()
    ):
        raise ValueError("Missing frozen decision")
    # Positive strong observation minus negative, normalized over order and sign.
    positive = (choices[:, :, :, :, :, 1] - choices[:, :, :, :, :, 0]).mean(3) / 2
    rate = []
    target = []
    given = []
    given_target = []
    p = np.array([2 / 7, 5 / 7])
    for world, mu in enumerate(law["mu"]):
        joint = p[:, None] * mu
        by_side = np.stack([joint[:, (side != i).astype(int)].T for i in range(2)])
        hits = 0.5 + 0.25 * np.einsum("brhstz,stz->brht", positive, by_side)
        known = 0.5 + 0.25 * np.einsum("hzs,zs->h", policy["target"], joint)
        rate.append(
            np.einsum(
                "sdh,brdht->brsdt", w[world], hits[:, :, :-2].reshape(2, 6, 3, 606, 64)
            )
        )
        target.append(np.einsum("sdh,dh->sd", w[world], known[:-2].reshape(3, 606)))
        index = -2 if world == 0 else -1
        given.append(hits[:, :, index])
        given_target.append(known[index])
    return {
        "rate": np.stack(rate, axis=2),
        "target": np.stack(target),
        "given": np.stack(given, axis=2),
        "givenTarget": np.array(given_target),
        "selectB": select,
    }


def screen(rate, pair):
    def margin(tickets):
        equal = tickets[:, :, :2, 1].mean(axis=(2, 4)).reshape(2, -1)
        return equal[:, 1] - np.delete(equal, 1, axis=1).max(1)

    gap = margin(rate)
    leave = np.stack([margin(rate[..., (pair != j).all(1)]) for j in range(8)])
    mean = rate.mean(-1)
    gain = (mean[:, 0, :2, 1, 1] - mean[:, 0, :2, 1, 0]).mean(-1)
    return {
        "mean": mean,
        "gain": gain,
        "gap": gap,
        "leave": leave,
        "candidate": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6961] != LOCK:
        raise ValueError("Different frozen decisions")
    law = io.load(src.DEST, PINS[6960])
    policy = io.load(fixed.DEST, LOCK)
    data = fixed.age.flip.data
    pair, side, _, _ = data.keys()
    np.testing.assert_array_equal(pair, io.load(data.DEST, PINS[6948])["pair"])
    result = integrate(law, policy, side)
    gain = result["givenTarget"][:2].mean() - result["target"][:2, 1, 0].mean()
    np.testing.assert_allclose(gain, law["targetGain"], atol=1e-13, rtol=0)
    return {
        "run": 6962,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6948, 6960, 6961)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": fixed.age.METHODS,
        "designs": src.DESIGNS,
        "layout": "Rate by backbone, reader, environment A/B/C, historical pairs 8/32, inspection design, ticket. SelectB and target-known hit by environment, pairs, design. Given means environment supplied, no hidden current cause.",
    }, {**result, **screen(result["rate"], pair)}


if __name__ == "__main__":
    io.save(DEST, *report())
