"""Observation-only selection over structural and switching alternatives."""

import json

import numpy as np
import rtm_repair_memodaydory_yarrowhawk as y

a, m, h = y.a, y.m, y.h
SEEDS = range(75701001, 75701009)
BANK = {
    f"k{k}r{int(100 * rate)}": (k, rate) for k in (3, 4) for rate in (0.0, 0.1, 0.3)
}


def effects(strength):
    r, f = strength
    q = (1 - r) / 2
    c = np.clip(f / max(r, 1.0e-10), 0, 1)
    emit = np.array([[r, f, 0], [r, 0, f], [r, 0, 0], [r, -q * c, 0]])
    command = np.array([[r, r, -r], [r, -r, r], [r, -r, -r], [r, -1, -r]])
    return emit, command


def likelihood(x, param, k):
    factors = (x @ effects(param[2])[0][:k].T).transpose(0, 1, 3, 2)
    return (1 + factors[:, :, :, None, :] * a.SIGN).prod(4)


def step(alpha, t, r):
    shifted = alpha @ t
    return (1 - r) * shifted + r * shifted.mean(1, keepdims=True)


def forward(x, param, k, r, start=None):
    initial, transition, _ = param
    evidence = likelihood(x, param, k)
    current = np.broadcast_to(initial / k, (len(x), k, 16)) if start is None else start
    score = np.zeros(len(x))
    seq = []
    for factor in evidence.transpose(1, 0, 2, 3):
        mass = current * factor
        scale = mass.sum((1, 2))
        score += np.log(scale)
        alpha = mass / scale[:, None, None]
        seq.append(alpha)
        current = step(alpha, transition, r)
    return current, np.stack(seq, 1), score


def read(current, param, task):
    k = current.shape[1]
    signed = current @ a.SIGN
    cmd = effects(param[2])[1][:k]
    out = (signed * cmd[:, task].transpose(1, 0, 2)).sum(1)
    prob = np.pad(current.sum(2), ((0, 0), (0, 4 - k)))
    return out, prob


def average(values, weights):
    return (np.stack(list(values.values()), axis=1) * weights[:, :, None]).sum(1)


def compare(x, param, task):
    scores = {}
    beliefs = {}
    evidence = []
    for name, (k, r) in BANK.items():
        state, _, lik = forward(x, param, k, r)
        scores[name], beliefs[name] = read(state, param, task)
        evidence.append(lik)
    ll = np.stack(evidence, 1)
    weights = np.exp(ll - ll.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    scores["mix"] = average(scores, weights)
    beliefs["mix"] = average(beliefs, weights)
    return scores, beliefs, weights


def grade(prob, mech):
    ok = prob.round(12).argmax(1)[:, None] + 1 == mech
    conf = prob.max(1)
    result = [int(ok.sum())]
    for limit in (0.5, 0.7):
        select = conf >= limit
        result.extend([int(4 * select.sum()), int(ok[select].sum())])
    return result


def observe(w):
    return m.evidence(h.record(w, h.base.schedule(len(w.task), "cycle")))


def assess(w, param):
    x = observe(w)
    prior, post, weights = compare(x, param, w.task)
    return {
        "scores": m.grade(w.task, h.query(w), prior, "k3r0"),
        "cause": {k: grade(q, w.mech[:, -1]) for k, q in post.items()},
        "weight": weights.sum(0).round(7).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param, _ = y.train(rng)
    return {"env": [assess(h.draw(rng, 128, i), param) for i in range(10)]}


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
