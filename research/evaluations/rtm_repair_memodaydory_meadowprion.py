"""All predictors commit to the two-output relation before one shared sensor reading."""

import json

import numpy as np
import rtm_repair_memodaydory_citrinejay as c

SEEDS = range(73301001, 73301011)


def evidence(log):
    prod = log.left * log.right
    return (log.action[..., None] == np.arange(3)) * prod[..., None] * 1.0


def peer(x):
    return (x.sum(2, keepdims=True) - x) / 3


def flat(h):
    return h.transpose(0, 2, 1, 3).reshape(len(h) * 4, -1)


def second(x):
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((x, x[:, i] * x[:, j]))


def features(h):
    local = flat(h[:, :, :, :1]).sum(1, keepdims=True)
    others = peer(h)
    both = np.concatenate((h, others), 3)

    def decay(k):
        return (
            (both * k ** np.arange(c.T - 1, -1, -1)[None, :, None, None])
            .sum(1)
            .reshape(-1, 6)
        )

    x = np.column_stack((decay(1.0), decay(0.6)))
    return {
        "scalar": local,
        "shared": (x[:, 0:1] + 3 * x[:, 3:4]) / 4,
        "passive": x[:, [0, 3, 6, 9]],
        "active": x,
        "quad": second(x),
        "linear": flat(both),
    }


def ridge(x, y, action):
    out = []
    for k in range(3):
        rows = action.ravel() == k
        v = x[rows]
        out.append(
            np.linalg.solve(v.T @ v + 8 * np.eye(x.shape[1]), v.T @ y.ravel()[rows])
        )
    return np.stack(out, 1)


def apply(x, beta, action):
    return (
        (x @ beta)[np.arange(len(x)), action.ravel()].reshape(action.shape).clip(-1, 1)
    )


def learn(h, action, y):
    return {k: ridge(x, y, action) for k, x in features(h).items()}


def predict(h, action, params):
    feats = features(h)
    scores = {k: apply(feats[k], v, action) for k, v in params.items()}
    scores["blind"] = np.zeros(action.shape)
    scores["pool"] = feats["scalar"].reshape(action.shape) / c.T
    return scores


def relation(facts):
    return facts.result.prod(-1)


def infer(side, reading, score):
    out = np.where(score == 0, 1, reading * np.sign(score))
    return np.where(
        side[:, :, None] == np.arange(2), reading[:, :, None], out[:, :, None]
    ).astype(int)


def grade(task, facts, priors, ref="blind"):
    y = facts.result
    answers = {k: infer(facts.side, facts.reading, p) for k, p in priors.items()}
    base = (answers[ref] == y).all(2)
    out = {}
    for key, ans in answers.items():
        hit = ans == y
        pair = hit.all(2)
        z = relation(facts)
        p = priors[key]
        assert np.all(np.isfinite(p)) and np.max(abs(p)) <= 1.00000001
        out[key] = [
            int(x.sum())
            for x in (
                hit[:, :, 0],
                hit[:, :, 1],
                pair,
                (np.where(p >= 0, 1, -1) == z),
                pair & ~base,
                base & ~pair,
                *(pair & (task == i) for i in range(3)),
            )
        ] + [round(float(((z - p) ** 2).sum()), 9)]
    return out


def train(rng):
    w = c.draw(rng, 512)
    h = evidence(c.record(w))
    y = relation(c.query(w))
    return learn(h, w.task, y), h, w.task, y


def test(params, rng, mode):
    w = c.draw(rng, 128, mode)
    h = evidence(c.record(w))
    scores = predict(h, w.task, params)
    return grade(w.task, c.query(w), scores)


def trial(seed):
    rng = np.random.default_rng(seed)
    model, *_ = train(rng)
    return [test(model, rng, i) for i in range(len(c.TEST))]


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
