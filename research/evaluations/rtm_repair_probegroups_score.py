"""R6965. Integrate evidence grouping decisions without sampling histories."""

import numpy as np
import rtm_repair_probegroups_policy as src

io, PINS = src.io, src.PINS
LOCK = "8cd594f89bb4213577bf1de68831ea3fea5d906df53ae482da13dfdb8a3ad74f"
COMMIT = "c17371076e4db017262d4e17147615c0fe5d77c9"
DEST = src.file(6965, "score")


def votes(post, mass, ends):
    """Average a thresholded affine score in each deployment environment."""
    if (
        len(post) == 0
        or mass.shape != (len(post), 4)
        or ends.shape[-2] != 2
        or not all(np.isfinite(x).all() for x in (post, mass, ends))
    ):
        raise ValueError("Invalid decision function")
    order = np.argsort(post)
    p = post[order]
    total = np.vstack([np.zeros(4), np.cumsum(mass[order], axis=0)])
    np.testing.assert_allclose(total[-1], 1, atol=1e-13, rtol=0)
    a, b = np.moveaxis(ends, -2, 0)
    slope = b - a
    direction = np.where(slope < 0, -1, 1)

    # Count scores below the lower and at or below the upper tie edge.
    def crossing(upper):
        left = np.zeros_like(a, dtype=int)
        right = left + len(p)
        while (left < right).any():
            mid = (left + right) // 2
            h = (a + p[mid.clip(max=len(p) - 1)] * slope) * direction
            lower = h <= 1e-12 if upper else h < -1e-12
            left = np.where(lower & (left < right), mid + 1, left)
            right = np.where(lower, right, mid)
        return total[left]

    return (total[-1] - crossing(True) - crossing(False)) * direction[..., None]


def integrate(policy, side, law):
    shape = (2, 6, 7, 2, 4, 64)
    rate = np.empty(shape)
    guess = np.empty(shape[2:-1])
    prob = np.array([2 / 7, 5 / 7])
    ind = src.base.age.flip.read.base.unpack(np.arange(1024)).astype(int)
    # Conditional contribution of the desired tool for each observed signal.
    joint = law["mu"][[0, 1, 1, 1]] * prob[:, None]
    by_side = np.stack(
        [joint[:, :, (side != i).astype(int)].transpose(0, 2, 1) for i in range(2)],
        axis=1,
    )
    for g, size in enumerate(src.SIZES):
        chosen = policy["size"] == size
        mass = policy["mass"][chosen]
        for k, p in enumerate(policy["post"][chosen].T):
            guess[g, k] = (0.5 + 0.5 * src.base.age.flip.read.vote(p - 0.5)) @ mass
            action = votes(p, mass, policy["ends"]).transpose(0, 1, 3, 2)[..., ind]
            collapsed = (action[:, :, :, :, :, 1] - action[:, :, :, :, :, 0]).mean(
                3
            ) / 2
            rate[:, :, g, k] = 0.5 + 0.25 * (collapsed * by_side).sum((3, 5))
    return {"rate": rate, "selectWeak": guess}


def compare(rate, guess, pair):
    identity = (1 - guess[:, :, :1] + guess[:, :, 1:]) / 2

    def margin(val):
        avg = val.mean(-1)
        balanced = (avg[..., 0] + avg[..., 1:].mean(-1)) / 2
        current = balanced[:, 0, src.SIZES.index(8), 1]
        others = np.delete(balanced.reshape(2, -1), 2 * src.SIZES.index(8) + 1, axis=1)
        return current - others.max(-1)

    gap = margin(rate)
    leave = np.stack([margin(rate[..., (pair != j).all(1)]) for j in range(8)])
    return {
        "mean": rate.mean(-1),
        "identify": identity,
        "worst": identity.min(-1),
        "gap": gap,
        "leave": leave,
        "candidate": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if PINS[6964] != LOCK:
        raise ValueError("Changed forecasts")
    policy = io.load(src.DEST, LOCK)
    law = io.load(src.base.src.DEST, PINS[6960])
    archive = src.base.age.flip.data
    pair, side, _, _ = archive.keys()
    np.testing.assert_array_equal(pair, io.load(archive.DEST, PINS[6948])["pair"])
    x = integrate(policy, side, law)
    return {
        "run": 6965,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6948, 6960, 6964)],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": src.base.age.METHODS,
        "rules": src.RULES,
        "sizes": src.SIZES,
        "worlds": src.WORLDS,
        "layout": "Expected hit by model, reader, group size, rule, deployment and ticket. Identify averages each of B,D,E against A. Gap is the preregistered 8-shared internal average over the three contrasts minus strongest remaining method.",
    }, {**x, **compare(x["rate"], x["selectWeak"], pair)}


if __name__ == "__main__":
    io.save(DEST, *report())
