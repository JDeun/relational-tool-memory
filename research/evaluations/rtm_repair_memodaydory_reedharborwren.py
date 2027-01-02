"""Cross-context transfer under peer agreement and adversarial target exceptions."""

import json

import numpy as np
import rtm_repair_memodaydory_snowcaperobin as s
from rtm_repair_memodaydory_snowcaperobin import q

SEEDS = range(158001001, 158001005)


def scene(seed, n, k):
    rng = np.random.default_rng(seed)
    env = [0, 3, 0, 3, 0, 3, 2, 7][k]
    peers = q.World(rng, 7 * n, env)
    world = q.World(rng, n, 1 if 2 <= k <= 5 else env)
    x = world.x
    if k in (3, 4):
        x = x._replace(left=x.right, right=x.left)
    return peers, world, x


def prior(switch):
    same = (1 - switch) * 0.5
    flip = switch * 0.5
    return np.stack([same, flip, flip, same], -1)


def update(model, peers, target):
    alternatives = np.array([model.switch, 1 - model.switch])
    base = prior(alternatives)
    source = q.factors(q.evidence(model, q.counts(peers)))
    masses = (source @ base.T).reshape(-1, 14, 2)
    weight = masses.prod(1)
    weight /= weight.sum(1, keepdims=True)
    w = np.repeat(weight, 2, axis=0)
    mixed = prior(w @ alternatives)
    likelihood = q.factors(q.evidence(model, q.counts(target)))
    dist = likelihood * mixed
    dist /= dist.sum(1, keepdims=True)
    # Full replay normalizes within each environment before mixing posteriors.
    peer_joint = q.replay(model, peers) @ base.T
    group = np.log(peer_joint).reshape(-1, 14, 2).sum(1)
    u = np.exp(group - group.max(1, keepdims=True))
    joint = q.replay(model, target)[:, None, :] * base
    z = joint.sum(2)
    env = np.repeat(u, 2, axis=0) * z
    env /= env.sum(1, keepdims=True)
    direct = np.sum(env[:, :, None] * joint / z[:, :, None], axis=1)
    error = float(abs(dist - direct).max())
    assert error < 2e-12
    return dist, direct, weight, error


def trial(seed, k, trained, n=1024):
    model, base, ops = trained
    peers, t, x = scene(seed, n, k)
    log = t.record()
    plog = peers.record()
    assert t.calls + peers.calls == 128 * n
    dist, ref, w, error = update(model, plog, log)
    r = q.trust(x, dist)
    h, d = s.inputs(x)

    def net(r, arm="memory"):
        return s.forward(base, h, d, r, ops[arm], arm)[0]

    p = net(r)
    direct = s.hidden(base, x, q.trust(x, ref), ops["memory"], "direct")[0]
    error = max(error, float(np.max(abs(p - direct))))
    assert error < 2.0e-12
    pred = {
        "memory": p.argmax(1),
        "direct": direct.argmax(1),
        "alone": net(q.margin(model, log, x)).argmax(1),
        "independent": net(q.margin(model._replace(switch=0.5), log, x)).argmax(1),
        "rule": q.choose(x, r),
        "adapter": net(r, "adapter").argmax(1),
        "output": net(r, "output").argmax(1),
    }
    np.testing.assert_array_equal(pred["direct"], pred["memory"])
    scores = {
        name: q.score(t.answer, pred["memory"], arr) for name, arr in pred.items()
    }
    return {
        "scores": scores,
        "error": error,
        "high": int((w[:, 0] > 0.5).sum()),
        "mass": float(w[:, 0].sum()),
    }


def batch(seed):
    trained = s.train(seed)
    return [trained[0], [trial(seed + 100 * k, k, trained) for k in q.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
