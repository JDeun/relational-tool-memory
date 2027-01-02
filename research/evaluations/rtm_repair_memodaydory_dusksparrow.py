"""Learn a question-dependent intervention from a calibrated posterior and raw signs."""

import json

import numpy as np
import rtm_repair_memodaydory_bluerail as m
import rtm_repair_memodaydory_eartheagle as a
import torch
from rtm_repair_memodaydory_eartheagle import b, c, vec

SEEDS = range(49701001, 49701003)
TRAIN = (
    (0.35, 0.85, 0.73, 0.82),
    (0.9, 0.52, 0.84, 0.73),
    (0.55, 0.73, 0.86, 0.56),
    (0.75, 0.71, 0.67, 0.9),
)
ARMS = ("base", "free", "gate", "center", "early", "output", "linear")


def inputs():
    x = vec(np.zeros((192, 9, 8)))
    x[:, :6, 0] = vec(np.repeat(m.OBS, 3, axis=0))
    x[:, :6, 1:4] = vec(np.repeat(np.eye(3), 2, axis=0))
    x[:, 8, 4:7] = vec(np.tile(np.eye(3), (64, 1)))
    x[:, 8, 7] = 1
    return x


def response(k, q):
    # Restore one component while preserving all other physical offsets.
    return (np.eye(3)[k] * (1 - np.eye(3)[q])).sum(1) == 0


def calibrated(rng, law):
    return m.fit(*m.sample(rng, law, 384, True))["common"]


def dataset(rng):
    rows = []
    for law in TRAIN:
        p = calibrated(rng, law)
        obs, k = m.sample(rng, law, 512)
        r = m.index(obs)
        q = rng.integers(3, size=len(r))
        rows.append((3 * r + q, p[r], 2 * response(k, q) - 1))
    i, v, y = map(np.concatenate, zip(*rows, strict=True))
    return torch.tensor(i), vec(v), vec(y)


def call(mode, net, state, cache, ids, p):
    w, read, gate, bias, coef = state
    raw, h, u = cache
    d = p - 1 / 3
    if mode == "linear":
        return (((raw[ids, -1, 4:7, None] * d[:, None, :]).flatten(1)) @ coef) + bias
    if mode == "base":
        return u[ids] @ read + bias
    if mode != "free":
        d = d * torch.softmax(h[ids, -1] @ gate, dim=1) * 3
    delta = d @ w
    if mode == "early":
        value = h[ids, -1] + delta
    elif mode == "output":
        value = u[ids] + delta
    else:
        value = a.last(net, h[ids], delta)
        if mode == "center":
            value = value - u[ids]
    return value @ read + bias


def learn(mode, net, w, read, cache, data, ids):
    i, p, y = data
    params = [
        w.repeat(3, 1).clone(),
        read.clone(),
        vec(np.zeros((8, 3))),
        vec(0.0),
        vec(np.zeros(9)),
    ]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.025)
    for j in ids:
        opt.zero_grad(set_to_none=True)
        score = call(mode, net, params, cache, i[j], p[j])
        b.losses(score, y[j]).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [v.detach() for v in params]


def assess(mass, pred, ref):
    success = pred[:, None, :] == m.TRUTH[None, :, :]
    change = (pred != ref)[:, None, :]
    count = success.sum(2)
    w = mass[:, :, None] / 3
    hit = (w * success).sum()
    pair = (mass * count * (count - 1) / 6).sum()
    fixed = (w * change * success).sum()
    lost = (w * change * ~success).sum()
    assert (
        abs(hit - fixed + lost - (w * (ref[:, None, :] == m.TRUTH[None, :, :])).sum())
        < 1.0e-10
    )
    return [float(x) for x in (hit, pair, fixed, lost)]


def review(net, cache, models, mass, p):
    ref = p > 0.5
    v = vec(np.repeat(p, 3, axis=0))
    ids = torch.arange(192)

    def run(name, data):
        return (
            (call(name, net, models[name], cache, ids, data) > 0).numpy().reshape(64, 3)
        )

    arms = {name: run(name, v) for name in ARMS}
    arms.update(
        direct=ref,
        off=run("gate", torch.ones_like(v) / 3),
        neg=run("gate", 2 / 3 - v),
        truth=m.post(mass) > 0.5,
    )
    # Every occurrence of one reported sign can be revised, retracted and reapplied.
    old = arms["gate"].copy()
    changes = []
    for j in range(6):
        new = np.arange(64) ^ (1 << j)
        key = (3 * new[:, None] + np.arange(3)).ravel()
        scores = call(
            "gate",
            net,
            models["gate"],
            cache,
            torch.tensor(key),
            vec(np.repeat(p[new], 3, axis=0)),
        )
        edit = (scores > 0).numpy().reshape(64, 3)
        assert np.array_equal(edit, old[new])
        assert np.array_equal(edit[new], old) and np.array_equal(edit[new][new], edit)
        changes.append(int((edit != old).sum()))
    return {
        "arms": {k: assess(mass, d, ref) for k, d in arms.items()},
        "changed": changes,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    data = dataset(rng)
    ids = torch.randint(
        2048, (2, a.STEPS, 64), generator=torch.Generator().manual_seed(seed + 6000)
    )
    net, head, w, read = a.setup(seed, ids[0], c.general(rng, 2048))
    x, y = c.general(rng, 1024)
    before = b.forward(net, x) @ head
    raw = inputs()
    cache = (raw, net.layer(raw, 0), b.forward(net, raw))
    models = {mode: learn(mode, net, w, read, cache, data, ids[1]) for mode in ARMS}
    env = [
        review(net, cache, models, m.density(law), calibrated(rng, law))
        for law in m.LAWS
    ]
    assert torch.equal(before, b.forward(net, x) @ head)
    return {"seed": seed, "env": env, "general": int((torch.sign(before) == y).sum())}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
