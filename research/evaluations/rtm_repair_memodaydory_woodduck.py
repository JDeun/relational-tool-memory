"""Causal read and delayed inspection of emitted tool symbols."""

import json
from random import Random

import rtm_repair_memodaydory_blueheron as b
import rtm_repair_memodaydory_greenwing as e
import rtm_repair_memodaydory_nuthatchbird as n
import rtm_repair_memodaydory_reedfinch as d
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_bluemagpie import expand
from rtm_repair_memodaydory_reedfinch import r
from rtm_repair_memodaydory_treemartin import comparison

D = r.D
SEEDS = range(43301001, 43301003)
TRAIN = (0, 1, 2, 7, 8)
FRESH = (3, 4, 5, 6)


def stream(g, n):
    x, y = comparison(g, e.stream(g, n)[0])
    x = torch.cat((x[:, :7], torch.zeros_like(x[:, 7:]), x[:, 7:]), 1)
    x[:, 7, 3] = 2.0
    x[:, 7, 4] = (r.coins(g, n) * 2 - 1).to(D)
    x[:, 6, :3] = (r.coins(g, n, 3) * 2 - 1).to(D)
    return x, y


def pretrain(g, net, w, tied):
    x, truth = stream(g, 2048)
    theta = torch.stack([a.mean(0) for a in net.w[n.K].split(n.WIDTH)])
    net.w[n.K] = expand(theta).clone()
    params = [
        v
        for k, v in net.w.items()
        if k.startswith(tuple(f"model.layers.{j}." for j in range(3))) and k != n.K
    ] + [w, theta if tied else net.w[n.K]]
    for v in params:
        v.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.015)
    for _ in range(192):
        ids = torch.randint(len(x), (64,), generator=g)
        opt.zero_grad(set_to_none=True)
        if tied:
            net.w[n.K] = expand(theta)
        scores = net.layer(e.hidden(net, x[ids]), 2)[:, -1] @ w
        loss = F.softplus(-scores * truth[ids]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    opt.zero_grad(set_to_none=True)
    for v in params:
        v.requires_grad_(False)
    if tied:
        net.w[n.K] = expand(theta)


def feature(s, obs, role):
    j, u, res = obs
    return [
        a * (1 - 2 * (u ^ ((i % 2) * res) ^ (role * res))) / sum(s)
        if i // 2 == j
        else 0.0
        for i, a in enumerate(b.p.diff(s))
    ]


def make(g, rng, worlds, count, rate=1):
    x, y = stream(g, 2 * len(worlds) * count)
    features = []
    labels = []
    events = []
    ids = []
    audits = []
    for world in worlds:
        for _ in range(count):
            h, check, c = b.instance(rng, world, rate)
            state, review = b.audit(h, check, rate)
            obs = b.observe(c, state)
            phases = [b.p.state(h, rate, k) for k in (None, check, None, check)]
            assert phases == [state, review, state, review]
            for role in (0, 1):
                f = [feature(s, obs, role) for s in phases]
                features.append(f)
                labels.append(1 - 2 * c[2 + role])
                ids.append(world)
                events.append(
                    [
                        [
                            h.count((k, 0)) - h.count((k, 1)),
                            sum(j == k for j, _ in h) - 2,
                        ]
                        for k in range(4)
                    ]
                )
                audits.append([*obs, role, check[1] != h[check[0]][1]])
    x[:, 2:6, 4:6] = torch.tensor(events, dtype=D)
    readout = torch.tensor(audits, dtype=D)
    x[:, 6, :3] = 1 - 2 * readout[:, :3]
    x[:, 6, 5] = 1 - 2 * readout[:, 3]
    x[:, 7, 4] = 0.0
    return {
        "x": x,
        "y": y,
        "t": torch.tensor(labels, dtype=D),
        "f": torch.tensor(features, dtype=D),
        "world": torch.tensor(ids),
        "tie": 1 - 2 * readout[:, 2] * readout[:, 3],
        "audit": readout[:, 4].bool(),
    }


def context(net, data):
    mid = e.hidden(net, data["x"][:, :7])
    return mid[:, 6], d.common(net, mid, 6)


def train(g, net, data):
    z, carry = context(net, data)
    w = 0.05 * r.rand(g, 4, 8)
    h = 0.05 * r.rand(g, 8)
    arms = {
        "add": [w.clone(), h.clone()],
        "odd": [w.clone(), h.clone()],
        "linear": [0.05 * r.rand(g, 4)],
    }
    params = [p.requires_grad_(True) for a in arms.values() for p in a]
    opt = torch.optim.Adam(params, lr=0.05)
    for _ in range(96):
        ids = torch.randint(len(z), (64,), generator=g)
        f = data["f"][ids, r.coins(g, 64)]
        t = data["t"][ids]
        prior = tuple(p[ids] for p in carry)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for name, arm in arms.items():
            if name == "linear":
                score = f @ arm[0]
            else:
                a, h = arm
                shift = f @ a
                score = d.step(net, z[ids] + shift, prior)[0] @ h
                if name == "odd":
                    score = (score - d.step(net, z[ids] - shift, prior)[0] @ h) * 0.5
            loss = loss + F.softplus(-t * score).mean() + 0.0002 * arm[0].square().sum()
        loss.backward()
        opt.step()
    return {k: [p.detach() for p in a] for k, a in arms.items()}


def classify(score, tie):
    return torch.where(score == 0, tie, score.sign())


def estimate(net, weights, data):
    z, prior = context(net, data)
    output = []
    err = 0.0
    for phase in range(4):
        f = data["f"][:, phase]
        score = {"posterior": f.sum(1), "linear": f @ weights["linear"][0]}
        for name in ("add", "odd"):
            w, h = weights[name]
            shift = f @ w

            def read(v, probe=h):
                nonlocal err
                a = d.step(net, v, prior, True)[0] @ probe
                ref = d.step(net, v, prior)[0] @ probe
                err = max(err, float((a - ref).abs().max()))
                assert torch.equal(classify(a, data["tie"]), classify(ref, data["tie"]))
                return a

            pos = read(z + shift)
            neg = read(z - shift)
            if name == "add":
                score.update(add=pos, reverse=neg, native=read(z))
            else:
                score[name] = (pos - neg) * 0.5
        output.append(score)
    assert err < 1e-10
    for t in range(2):
        assert torch.equal(data["f"][:, t], data["f"][:, t + 2])
        for key in output[t]:
            assert torch.equal(output[t][key], output[t + 2][key])
    return {
        k: torch.stack([classify(out[k], data["tie"]) for out in output[:2]], 1)
        for k in output[0]
    }, err


def rows(pred, data):
    ok = (pred == data["t"]).view(-1, 2)
    groups = []
    for j in range(9):
        v = ok[data["world"][::2] == j]
        groups.append(
            [int(v.sum()), int(v.all(1).sum()), int(v[:, 0].sum()), int(v[:, 1].sum())]
        )
    return groups


def feedback(net, head, data):
    values = {}
    for t in (0, 1, -1):
        x = data["x"].clone()
        x[:, 7, 4] = t
        values[t] = net.layer(e.hidden(net, x), 2)[:, -1] @ head
    return values


def visible(values, speech):
    return torch.where(speech > 0, values[1], values[-1])


def assess(net, head, data, arms):
    predictions, err = estimate(net, arms, data)
    values = feedback(net, head, data)
    truth = data["t"]
    y = data["y"]
    base = values[0]
    result = {}
    for key, answer in predictions.items():
        spoken, now = answer.unbind(1)
        # Content is kept in a one-bit register, not in the neutral recurrent path.
        saved = spoken > 0
        echo = saved.to(D) * 2 - 1
        assert torch.equal(echo, spoken)
        active = visible(values, spoken)
        result[key] = {
            "before": rows(spoken, data),
            "after": rows(now, data),
            "edit": e.delta(now, spoken, truth),
            "flag": int(((echo != now) == (spoken != truth)).sum()),
            "echo": int((echo == spoken).sum()),
            "use": int((((base * echo) > 0) == ((y * spoken) > 0)).sum()),
            "visible": e.delta(active, base, y),
            "changed": int((spoken != predictions["native"][:, 0]).sum()),
            "affected": int(
                (
                    (active > 0) != (visible(values, predictions["native"][:, 0]) > 0)
                ).sum()
            ),
        }
    general = int(((base > 0) == (y > 0)).sum())
    return {
        "arms": result,
        "n": len(y),
        "general": general,
        "qualified": general >= 0.75 * len(y),
        "err": err,
        "forced": e.delta(values[1], values[-1], y),
    }


def experiment(seed, tied):
    rng = Random(seed)
    g, _, net, head = r.init(seed)
    pretrain(g, net, head, tied)
    weights = train(g, net, make(g, rng, TRAIN, 128))
    test = make(g, rng, range(9), 96)
    return assess(net, head, test, weights)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [
        {"seed": seed, "free": experiment(seed, False), "tied": experiment(seed, True)}
        for seed in seeds
    ]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
