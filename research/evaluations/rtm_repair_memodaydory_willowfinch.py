"""Choose one intervention at a time to infer an unknown tool wiring."""

import json
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_russetfalcon as r
from rtm_repair_memodaydory_russetfalcon import m

SEEDS = range(50101001, 50101009)
LAWS = tuple(
    np.r_[np.array(w) / sum(w), np.array(a) / 16]
    for w, a in (
        ((3, 2, 3), (5, 10, 13, 12)),
        ((2, 3, 1), (11, 12, 10, 13)),
        ((4, 3, 3), (1, 12, 13, 12)),
        ((3, 5, 2), (14, 11, 13, 10)),
    )
)
PERM = np.array(list(permutations(range(3))))
TIMES = (0, 3, 6, 12, 24)


def entropy(p):
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def policy(belief, p):
    scores = 0.125 + 0.75 * p[PERM]
    info = entropy(belief @ scores) - belief @ entropy(scores)
    return int(np.argmax(info))


def intervene(cause, action, wiring):
    # Set the selected physical error to zero. Other components do not change.
    offsets = [0, 0, 0]
    offsets[cause] = 1
    offsets[wiring[action]] = 0
    return int(sum(offsets) == 0)


def factor(post, row, action, reply):
    probs = 0.125 + 0.75 * post[row, PERM[:, action]]
    return probs if reply else 1 - probs


def normalize(w):
    return w / w.sum()


def update(post, ledger):
    w = np.ones(6) / 6
    for event in ledger:
        w = normalize(w * factor(post, *event))
    return w


def predict(post, w):
    return np.einsum("nkj,k->nj", post[:, PERM], w)


def intervene_all(post, rows, causes, wiring, choices, noise, active):
    ledger = []
    spoken = []
    w = np.ones(6) / 6
    snapshots = [w]
    for i, (row, cause) in enumerate(zip(rows, causes, strict=True)):
        q = policy(w, post[row]) if active else int(choices[i])
        spoken.append(int(w @ post[row, PERM[:, q]] > 0.5))
        return_bit = intervene(cause, q, wiring) ^ int(noise[i])
        event = (row, q, return_bit)
        ledger.append(event)
        w = normalize(w * factor(post, *event))
        snapshots.append(w)
    return snapshots, tuple(ledger), tuple(spoken)


def replay(post, w, ledger, spoken):
    original = tuple(zip(ledger, spoken, strict=True))
    assert np.allclose(update(post, ledger), w, atol=1.0e-13, rtol=0)
    changed = 0
    base = predict(post, w) > 0.5
    for j, (row, a, y) in enumerate(ledger):
        modified = (row, a, 1 - y)
        corrected = ledger[:j] + (modified,) + ledger[j + 1 :]
        b = update(post, corrected)
        ratio = factor(post, *modified) / factor(post, row, a, y)
        new = normalize(w * ratio)
        restored = normalize(new / ratio)
        assert np.allclose(b, new, atol=1.0e-13, rtol=0)
        assert np.allclose(restored, w, atol=1.0e-13, rtol=0)
        assert np.allclose(normalize(restored * ratio), b, atol=1.0e-13, rtol=0)
        assert tuple(zip(ledger, spoken, strict=True)) == original
        changed += int(np.any((predict(post, b) > 0.5) != base))
    return changed


def prepare(rng, law, n=24):
    index = int(rng.integers(6))
    raw = r.sample(rng, law, 512)[0]
    fit = r.improve(raw, r.moments(raw))[0]
    post = m.post(r.joint(fit).sum(2))
    x, k = r.sample(rng, law, n)
    rows = m.index(x)
    actions = rng.integers(3, size=n)
    noise = rng.random(n) < 0.125
    return index, post, (rows, k, PERM[index], actions, noise)


def trial(seed):
    rng = np.random.default_rng(seed)
    env = []
    for law in LAWS:
        index, p, data = prepare(rng, law)
        mass = r.joint(law).sum(2)[:, PERM[index]]
        trials = []
        for active in (False, True):
            steps, ledger, spoken = intervene_all(p, *data, active)
            history = []
            for t in TIMES:
                w = steps[t]
                k = np.argmax(w)
                soft = predict(p, w)
                hard = p[:, PERM[k]]
                history.append(
                    {
                        "t": t,
                        "identified": int(k == index),
                        "weight": float(w[index]),
                        "soft": m.grade(mass, soft, hard),
                        "hard": m.grade(mass, hard, hard),
                    }
                )
            trials.append(
                {"history": history, "changed": replay(p, steps[-1], ledger, spoken)}
            )
        env.append(trials)
    return {"seed": seed, "env": env}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
