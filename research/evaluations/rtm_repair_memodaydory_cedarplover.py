"""Evidence-based retesting. The simulator reveals a discrepancy only after selection."""

import json

import numpy as np
import rtm_repair_memodaydory_fernrail as f

SEEDS = range(59201001, 59201017)
TEST = (
    (5, 0.25, 0.25, 0.2),
    (6, 0.4, 0.5, 0.5),
    (7, 0.65, 1.0, 0.8),
    (8, 0.8, 1.3, 0.5),
)
BITS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
PRIOR = np.array([0.5] + [1 / 16] * 8)
BUDGETS = (0, 1, 2, 4, 8)


def sample(rng, env):
    clean, label = f.packet(rng, env[:3])
    j = int(rng.integers(1, 9)) if rng.random() < env[3] else 0
    record = f.edit(clean, j)
    mass, _ = f.infer(record)
    return mass.mean(0) * PRIOR[:, None], j, label


def norm(p):
    return p / p.sum((1, 2), keepdims=True)


def utility(x):
    split = x @ BITS
    return np.stack(
        (np.maximum(split, x.sum(-1, keepdims=True) - split).mean(-1), x.max(-1)), -1
    )


def decide(x):
    return ((x @ BITS) > x.sum(-1, keepdims=True) / 2 + 1.0e-13).astype(int), x.round(
        13
    ).argmax(-1)


def choices(p):
    yes = p[:, 1:]
    no = p.sum(1, keepdims=True) - yes
    return utility(yes) + utility(no)


def next_index(p, policy, used):
    mass = p[:, 1:].sum(2)
    if policy == "order":
        score = np.zeros_like(mass)
    elif policy == "find":
        score = mass
    else:
        score = choices(p)[:, :, int(policy == "pair")]
    return 1 + np.where(used, -np.inf, score.round(12)).argmax(1)


def update(p, ix, positive):
    match = np.arange(9)[None, :] == ix[:, None]
    return norm(p * (match == positive[:, None])[:, :, None])


def grade(p, initial, label):
    a, b = decide(p.sum(1))
    x, y = initial
    true = BITS[label]
    hit = a == true
    was = x == true
    return np.column_stack(
        (
            hit.mean(1),
            b == label,
            (hit & ~was).mean(1),
            (~hit & was).mean(1),
            (b == label) & (y != label),
            (b != label) & (y == label),
        )
    )


def route(base, loc, label, policy):
    row = np.arange(len(base))
    p = base.copy()
    initial = decide(p.sum(1))
    used = np.zeros((len(p), 8), bool)
    done = np.zeros(len(p), bool)
    hidden = base[:, 0].sum(1) > 0
    edits = np.zeros(len(p), int)
    out = []
    for step in range(9):
        if step in BUDGETS:
            hits = grade(p, initial, label)
            out.append(
                np.r_[
                    hits.sum(0),
                    used.sum(),
                    done.sum(),
                    ((edits > 0) & (edits != loc)).sum(),
                    (done & hidden).sum(),
                ].tolist()
            )
        if step == 8:
            break
        ix = next_index(p, policy, used)
        used[row[~done], ix[~done] - 1] = True
        positive = (loc == ix) & ~done
        edits[positive] = ix[positive]
        p[~done] = update(p[~done], ix[~done], positive[~done])
        done |= positive
    return out


def score(data):
    x, loc, label = map(np.stack, zip(*data, strict=True))
    p = norm(x)
    sure = p[:, 0].sum(1) > 0
    fallback = p[:, 0] / np.maximum(1.0e-100, p[:, 0].sum(1, keepdims=True))
    a, b = decide(fallback)
    top = p.sum(2).round(13).argmax(1)
    hard = [
        len(label),
        int((loc > 0).sum()),
        int((~sure).sum()),
        int(((loc > 0) & sure).sum()),
        float(((a == BITS[label]).mean(1) * sure).sum()),
        int(((b == label) & sure).sum()),
        int(((top > 0) & (top == loc)).sum()),
        int(((top > 0) & (top != loc)).sum()),
    ]
    return {
        "hard": hard,
        "arms": {
            k: route(p, loc, label, k) for k in ("order", "find", "single", "pair")
        },
    }


def study(seeds=SEEDS):
    def trial(rng):
        return [score([sample(rng, e) for _ in range(32)]) for e in TEST]

    return [trial(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
