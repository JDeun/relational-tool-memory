"""LOTUS. Fresh paired mixed sensors with related roles and transfer signs."""

import json
from itertools import product
from random import Random

SEED = 1791101
ARMS = (0,) * 9 + (1,) * 3 + (2,) * 3 + (3,)
LAWS = tuple(product((-1, 1), (-1, 1), (-2, 0, 2)))
STATES = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def population(law):
    a, b, c = law
    probs = [4 + a * r + b * t + c * r * t for r, t in STATES]
    if sum(probs) != 16 or min(probs) < 0:
        raise ValueError("invalid binary law")
    return tuple(pair for pair, n in zip(STATES, probs, strict=True) for _ in range(n))


def read(x, s, low, coin):
    return x if coin < (1 if low else 3) else s


def sample(law, direction, rng, blocks=64):
    targets = population(law)
    observed = []
    cases = []
    for arm in ARMS * blocks:
        r, c = rng.choice(targets)
        left, right = rng.randrange(4), rng.randrange(4)
        h = read(r, direction * c, arm // 2, left)
        k = read(c, -direction * r, arm % 2, right)
        observed.append(str(STATES.index((h, k))))
        cases.append("0123456789abcdef"[4 * left + right] + str(STATES.index((r, c))))
    return "".join(observed), "".join(cases)


def generate():
    rng = Random(SEED)
    jobs = list(product(range(len(LAWS)), (-1, 1), range(4)))
    rng.shuffle(jobs)
    reports = []
    audit = []
    truth = []
    for i, z, j in jobs:
        obs, latent = sample(LAWS[i], z, rng)
        reports.append(obs)
        audit.append(latent)
        truth.append(
            {
                "device": i,
                "direction": z,
                "repeat": j,
                "moments": [x / 4 for x in LAWS[i]],
            }
        )
    return {
        "observed": reports,
        "audit": audit,
        "truth": truth,
        "arms": ARMS,
        "seed": SEED,
        "legend": "arms HH HL LH LL; signs -- -+ +- ++; audit per event base16 paired sensor coins then latent sign index",
    }


if __name__ == "__main__":
    print(json.dumps(generate(), sort_keys=True, separators=(",", ":")))
