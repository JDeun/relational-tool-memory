"""Jointly matched active probes with posterior expected single-question utility."""

import json

import numpy as np
import rtm_repair_memodaydory_willowfinch as w

SEEDS = range(50501001, 50501129)
TIMES = (3, 6, 12, 24)
MODES = ("random", "information", "utility")


def estimate(rng, law):
    raw = w.r.sample(rng, law, 512)[0]
    p = w.r.improve(raw, w.r.moments(raw))[0]
    mass = w.r.joint(p).sum(2)
    return w.m.post(mass), mass.sum(1)


def pool(p, f):
    # Each row is a hypothetical wiring, each column a future observation and question.
    return (p[:, w.PERM].transpose(1, 0, 2) - 0.5).reshape(6, -1) * (
        np.repeat(f, 3) / 3
    )


def decide(posterior, at, benefit, mode):
    chances = 0.125 + 0.75 * at[w.PERM]
    info = w.entropy(posterior @ chances) - posterior @ w.entropy(chances)
    if mode == "information":
        return int(np.argmax(info))
    # The normalization of each future belief cancels its outcome probability.
    scores = (posterior[:, None] * chances).T @ benefit
    other = posterior @ benefit - scores
    gain = (np.abs(scores) + np.abs(other)).sum(1)
    return int(np.argmax(np.where(gain >= gain.max() - 1.0e-13, info, -np.inf)))


def rollout(mode, post, table, raw, choices, perform):
    belief = np.ones(6) / 6
    saved = []
    for i, row in enumerate(raw):
        act = choices[i] if mode == "random" else decide(belief, post[row], table, mode)
        observed = perform(i, act)
        belief = w.normalize(belief * w.factor(post, row, act, observed))
        if i + 1 in TIMES:
            saved.append(belief)
    return saved


def experiment(rng, law):
    assignment = int(rng.integers(6))
    post, freq = estimate(rng, law)
    table = pool(post, freq)
    x, k = w.r.sample(rng, law, 24)
    rows = w.m.index(x)
    choices = rng.integers(3, size=24)
    noise = rng.random(24) < 0.125

    def perform(i, act):
        return w.intervene(k[i], act, w.PERM[assignment]) ^ int(noise[i])

    probs = w.r.joint(law).sum(2)[:, w.PERM[assignment]]
    out = []
    for mode in MODES:
        actions = rollout(mode, post, table, rows, choices, perform)
        metrics = []
        for belief in actions:
            p = w.predict(post, belief)
            correct = (p[:, None, :] > 0.5) == w.m.TRUTH[None, :, :]
            n = correct.sum(2)
            metrics.append(
                [
                    float((probs * n / 3).sum()),
                    float((probs * n * (n - 1) / 6).sum()),
                    float(np.argmax(belief) == assignment),
                ]
            )
        out.append(metrics)
    return out


def compare(data):
    pairs = []
    for i, j in ((1, 0), (2, 0), (2, 1)):
        diff = data[:, :, i, 2] - data[:, :, j, 2]
        d = diff.mean(1)
        mu = d.mean(0)
        se = d.std(0, ddof=1) / np.sqrt(len(d))
        leave = np.stack([np.delete(diff, k, axis=1).mean((0, 1)) for k in range(4)])
        pairs.append(
            {
                "arms": [MODES[i], MODES[j]],
                "mean": mu.tolist(),
                "se": se.tolist(),
                "lo": (mu - 1.96 * se).tolist(),
                "hi": (mu + 1.96 * se).tolist(),
                "leave": leave.tolist(),
                "pass12": bool(
                    (mu[:2] > 0).all()
                    and (leave[:, :2] > 0).all()
                    and mu[0] > 1.96 * se[0]
                ),
            }
        )
    return pairs


def study(seeds=SEEDS):
    trials = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        trials.append([experiment(rng, law) for law in w.LAWS])
    data = np.array(trials)
    return {
        "seeds": list(seeds),
        "averages": data.mean((0, 1)).tolist(),
        "tests": compare(data),
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
