"""Learn whether a transport reversal is confined to a subset of rows."""

import json

import numpy as np
import rtm_repair_memodaydory_ashwaterjay as i
import rtm_repair_memodaydory_dawnwillowgull as b
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(200701001, 200701005)
CUTS = (0, 4, 8, 12, 16)


def ranks(R):
    p = np.sort(R.reshape(-1, R.shape[-1]), axis=1)
    return np.argsort(np.argsort(p[:, -2] - p[:, -1], kind="stable")).reshape(
        R.shape[:2]
    )


def setup(seed, k):
    # Only this physical simulator and the post-score audit know the boundary.
    env = b.w.stream(seed, 9)
    cut = int(env.choice((*CUTS, -1)))
    inverse = bool(env.integers(2))
    R, F, law, device = b.w.world(seed, k, 2 if cut < 0 else 0)
    flip = (ranks(R) < cut) ^ inverse
    actual = np.where(flip[..., None], b.w.swap(law), law)

    def measure(bits, row):
        return sensor(bits ^ flip.ravel()[row, None], row)

    sensor = device(True, 5)

    def check(pick, fixed, single):
        key = b.w.wiring(seed)[0]
        truth = None if cut < 0 else (cut, key, inverse)
        return [
            int(pick == truth),
            int((pick is None and cut < 0) or (pick is not None and pick[0] == cut)),
            int(fixed == truth),
            int(single == truth),
            int(cut < 0),
        ]

    return R, F, actual, measure, check


def fit(bits, rowrank, y, cuts=CUTS):
    x = 1.0 - 2.0 * bits
    scores = np.array([((1.0 - 2.0 * (rowrank < cut)) * y) @ x for cut in cuts]) / len(
        y
    )
    j, k = np.unravel_index(abs(scores).argmax(), scores.shape)
    if abs(scores[j, k]) <= np.sqrt(2.0 * np.log(12 * len(cuts) / 0.05) / len(y)):
        return None
    return cuts[j], int(k), bool(scores[j, k] < 0)


def prepare(seed, k, history):
    R, F, law, sensor, check = setup(seed, k)
    rank = ranks(R)
    rng = b.w.stream(seed, 21)
    ids = rng.choice(np.flatnonzero(rank.ravel() < 24), 384)
    x = rng.choice([False, True], size=(384, 6))
    y = sensor(x, ids)
    obs = rank.ravel()[ids]
    main = fit(x, obs, y)
    fixed = fit(x, obs, y, (8,))
    single = fit(x, obs, y, (0,))
    few = fit(x[:192], obs[:192], y[:192])

    def project(est):
        if est is None:
            return R
        cut, j, inv = est
        return b.w.c.shift.predict(R, F[..., j] ^ (rank < cut) ^ inv, history[1])

    _, other = b.w.tables(R, F, history, None)
    other.update(
        reference=project(single), complete=project(fixed), complement=project(few)
    )
    data = [0, 384, int(main is None), int(main is not None and main[2])]
    diag = [int(main is not None and main[0] == t) for t in CUTS]
    return (
        (project(main), law, other),
        {"probe": data, "decisions": diag},
        lambda: check(main, fixed, single),
    )


def trial(seed, k, trained, n=256):
    return i.study_one(seed, k, trained, n, prepare, 0.35)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
