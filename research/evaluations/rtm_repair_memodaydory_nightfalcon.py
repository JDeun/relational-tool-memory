"""Learn exchangeable tool relations from unsummarized agreement counts."""

import json
from random import Random

import rtm_repair_memodaydory_piedfalcon as s
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_barbetbird import D, d, e, pretrain, r, t
from rtm_repair_memodaydory_piedfalcon import m

SEEDS = range(44501001, 44501004)


def features(state, i):
    return [state[i]] + [state[j] for j in m.K if j != i]


def make(g, rng, count):
    x, y = t.stream(g, 8 * count)
    x[:, 7, 4] = 0.0
    f = []
    direct = []
    labels = []
    dirs = []
    signs = []
    events = []
    questions = []
    for env in m.KEYS:
        for _ in range(count):
            item = s.case(rng, env)
            memory, trace = s.repair(item, m.MIX)
            assert len(memory) == 6
            for i in item[2]:
                sign = item[1][-1][i][0]
                signs.append(sign)
                events.append([[a - b, a + b - 1] for a, b in trace[0][0]])
                questions.append([float(i == j) for j in m.K] + [0.0, sign])
                f.append([features(row[0], i) for row in trace])
                direct.append([sign * m.actions(row[0], m.MIX)[i] for row in trace])
                dirs.append(item[0][i])
            labels.extend(s.inspect(item))

    def vec(a):
        return torch.tensor(a, dtype=D)

    x[:, 2:6, 4:6] = vec(events)
    x[:, 6, :6] = vec(questions)
    return {
        "x": x,
        "y": y,
        "f": vec(f) / 6,
        "t": vec(labels),
        "tie": vec(signs),
        "direct": vec(direct),
        "dirs": vec(dirs),
    }


def score(name, weights, f, sign, net=None, z=None, prior=None, direct=False):
    a, b, w, h = weights
    others = f[:, 1:]
    if name == "single":
        others = torch.zeros_like(others)
    if direct:
        pooled = sum(torch.tanh(others[:, i] @ a + b) for i in range(3))
    else:
        pooled = torch.tanh(others @ a + b).sum(1)
    x = torch.cat((f[:, 0], pooled), 1) * sign[:, None]
    shift = x @ w
    if name != "adapter":
        return (shift.tanh() * h).sum(1) if direct else shift.tanh() @ h

    def branch(v):
        return d.step(net, v, prior, not direct)[0]

    return (branch(z + shift) - branch(z - shift)) @ h * 0.5


def train(g, net, data):
    z, carry = t.context(net, data)
    init = [0.35 * r.rand(g, *size) for size in ((2, 4), (4,), (6, 8), (8,))]
    arms = {
        k: [a.clone().requires_grad_() for a in init]
        for k in ("adapter", "dedicated", "single")
    }
    opt = torch.optim.Adam([p for w in arms.values() for p in w], lr=0.035)
    for _ in range(160):
        ids = torch.randint(len(z), (64,), generator=g)
        f = data["f"][ids, r.coins(g, 64)]
        sign = data["tie"][ids]
        prior = tuple(p[ids] for p in carry)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for k, w in arms.items():
            pred = score(k, w, f, sign, net, z[ids], prior)
            loss = (
                loss
                + F.softplus(-pred * data["t"][ids]).mean()
                + 0.0001 * sum(a.square().sum() for a in w)
            )
        loss.backward()
        opt.step()
    return {k: [p.detach() for p in w] for k, w in arms.items()}


def evaluate(net, weights, data):
    z, prior = t.context(net, data)
    answer = []
    counts = {k: sum(p.numel() for p in w) for k, w in weights.items()}
    for j in range(4):
        f = data["f"][:, j]
        sign = data["tie"]
        outputs = {"pool": sign, "posterior": data["direct"][:, j]}
        for name, arm in weights.items():
            context = (net, z, prior) if name == "adapter" else (None, None, None)
            value = score(name, arm, f, sign, *context)
            alt = score(name, arm, f, sign, *context, direct=True)
            outputs[name] = t.classify(value, sign)
            outputs[name + "_negative"] = t.classify(-value, sign)
            outputs[name + "_direct"] = t.classify(alt, sign)
            assert torch.equal(outputs[name], outputs[name + "_direct"])
        answer.append(outputs)
    assert torch.equal(data["f"][:, :2], data["f"][:, 2:])
    for k in (0, 1):
        for key, v in answer[k].items():
            assert torch.equal(v, answer[k + 2][key])

    def measure(name):
        u, b = answer[0][name], answer[1][name]
        before, hit = u == data["t"], b == data["t"]
        ref = answer[1]["posterior"] == data["t"]
        return {
            "env": hit.view(4, -1).sum(1).tolist(),
            "pair": hit.view(4, -1, 2).all(2).sum(1).tolist(),
            "direction": [
                [int(hit[data["dirs"] == a].sum()), int((data["dirs"] == a).sum())]
                for a in (1, -1, 0)
            ],
            "fix": int((hit & ~ref).sum()),
            "lost": int((ref & ~hit).sum()),
            "change": int((b != u).sum()),
            "old": int(before.sum()),
            "new": int(hit.sum()),
        }

    return {k: measure(k) for k in answer[0]}, counts


def experiment(seed):
    g, _, net, head = r.init(seed)
    rng = Random(seed)
    pretrain(g, rng, net, head)
    weights = train(g, net, make(g, rng, 128))
    data = make(g, rng, 128)
    score = net.layer(e.hidden(net, data["x"]), 2)[:, -1] @ head
    arms, counts = evaluate(net, weights, data)
    assert torch.equal(score, net.layer(e.hidden(net, data["x"]), 2)[:, -1] @ head)
    return {
        "seed": seed,
        "arms": arms,
        "counts": counts,
        "general": int((score.sign() == data["y"]).sum()),
        "n": len(score),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [experiment(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
