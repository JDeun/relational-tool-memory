"""SWIFTLET. Select a verification on an unlabelled device using two live hypotheses."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_hornbill as h
import torch

a, b, t, g, DT = h.a, h.b, h.t, h.g, h.DT
SEEDS = range(1879101, 1879105)
COST = 1 / 64
T = 8
N = 1536
R = 11 / 16
P = 19 / 32
ACT = ("none", "prior", "clone")
POS = torch.tensor([1.0, -1.0], dtype=DT)


def draw(seed, n, p):
    rng = torch.Generator().manual_seed(seed)

    def bit(m, k):
        return torch.randint(m, (n, k), generator=rng)

    theta = 2 * (bit(32, 1) < round(p * 32)).long() - 1
    truth = 2 * bit(2, T) - 1
    before = torch.cat((torch.ones_like(truth[:, :1]), truth[:, :-1]), 1)
    prefer = theta * before > 0
    strong = truth * (1 - 2 * (bit(32, T) >= 27).long())
    weak = 2 * bit(2, T) - 1
    left = torch.where(prefer, strong, weak)
    right = torch.where(prefer, weak, strong)
    tokens = 12 + 2 * (left > 0).long() + (right > 0).long()
    words = torch.cat((24 + bit(8, 1), torch.full((n, 1), 5), tokens), 1)
    return words, Device(theta[:, 0], truth[:, -2], seed + 10000), truth[:, -1]


def force(theta, seed):
    # New device run, external setting fixed at +1. Never uses the target result.
    rng = torch.Generator().manual_seed(seed)
    n = len(theta)
    y = 2 * torch.randint(2, (n,), generator=rng) - 1
    strong = y * (1 - 2 * (torch.randint(32, (n,), generator=rng) >= 27).long())
    weak = 2 * torch.randint(2, (n,), generator=rng) - 1
    left = torch.where(theta > 0, strong, weak)
    right = torch.where(theta > 0, weak, strong)
    return torch.stack([left, right], 1).to(DT), y.to(DT)


class Device:
    def __init__(self, theta, prior, seed):
        self._theta = theta
        self._prior = prior
        self._seed = seed

    def ask(self, action):
        if action.shape != self._prior.shape or not bool(
            ((action >= 0) & (action <= 2)).all()
        ):
            raise ValueError("one action per tool")
        reply = torch.zeros_like(action, dtype=DT)
        check = action == 1
        reply[check] = self._prior[check].to(DT)
        clone = action == 2
        # Same potential intervention per device for a paired comparison.
        # Keep only responses for the selected indices.
        if clone.any():
            x, y = force(self._theta, self._seed)
            reply[clone] = (x[clone, 0] - x[clone, 1]) * y[clone] / 2
        return reply


class Model(NamedTuple):
    r: float
    p: float
    encoder: torch.Tensor


def learn(stack, seed, n=4096):
    theta = (
        2
        * (
            torch.randint(32, (n,), generator=torch.Generator().manual_seed(seed)) < 19
        ).long()
        - 1
    )
    x, y = force(theta, seed + 100)
    # Only the reports and the actual probe response are used to estimate r,p.
    r = float(((x[:, 0] + x[:, 1]) * y).mean().clamp(0.01, 0.99))
    bias = float((((x[:, 0] - x[:, 1]) * y).mean() / r).clamp(-0.99, 0.99))
    ids = 12 + 2 * (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    embedding = stack.ctx.net.w["model.embed_tokens.weight"][ids]
    target = torch.stack([x.mean(1), (x[:, 0] - x[:, 1]) / 2], 1)
    encoder = torch.linalg.pinv(embedding) @ target
    if float((embedding @ encoder - target).abs().max()) > 1e-9:
        raise ArithmeticError("code failure")
    return Model(r, (1 + bias) / 2, encoder)


def evolve(state, z, memory=None):
    if memory is None:
        return z[:, :1] + state * POS * z[:, 1:2]
    view = memory.clone()
    view[:, 0, 0, :] = 1
    view[:, 0, 1, :] = state * POS
    view[:, 0, 2, :] = 0
    q = torch.cat((z, torch.ones_like(z[:, :1])), 1)
    length = (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    raw = (view[:, 0] * (q / length)[:, :, None]).sum(1) / (3**0.5)
    return raw * (length * (3**0.5))


def process(stack, model, tape, internal):
    path = [torch.ones(len(tape.rows[0].x), 2, dtype=DT)]
    for frame in tape.rows:
        z = (frame.x @ model.encoder) * model.r
        new = evolve(path[-1], z, frame.state if internal else None)
        path.append(new)
    return torch.stack(path, 1), z


def readout(path, z, r, p):
    # Joint signed mass of the target for each possible response.
    m = path[:, -2]
    now = path[:, -1]
    weights = torch.tensor([p, 1 - p], dtype=DT)
    immediately = now @ weights
    check = []
    for y in (-1, 1):
        next_y = z[:, :1] + POS * y * z[:, 1:2]
        check.append(((1 + y * m) / 2 * next_y) @ weights)
    clone = []
    for e in (-1, 0, 1):
        likelihood = (1 + POS * r * e) / (4 if e else 2)
        clone.append(now @ (weights * likelihood))
    table = [immediately[:, None], torch.stack(check, 1), torch.stack(clone, 1)]
    value = torch.stack([0.5 + 0.5 * v.abs().sum(1) for v in table], 1)
    value[:, 1:] -= COST
    return table, value


def query(model, path, z, ask, mode):
    p = 0.5 if mode == "neutral" else model.p
    table, value = readout(path, z, model.r, p)
    if mode in ACT:
        action = torch.full((len(z),), ACT.index(mode))
    else:
        action = value.round(decimals=10).argmax(1)
    received = ask(action)
    margin = table[0][:, 0].clone()
    for i in (1, 2):
        ids = (action == i).nonzero().flatten()
        idx = (received[ids] > 0).long() if i == 1 else received[ids].long() + 1
        margin[ids] = table[i][ids, idx]
    if not bool(torch.isfinite(margin).all()):
        raise ArithmeticError("invalid score")
    return action, torch.where(margin >= -1e-10, 1, -1)


def predict(stack, model, words, ask):
    tape = h.capture(stack, words)
    internal, z = process(stack, model, tape, True)
    direct, w = process(stack, model, tape, False)
    gap = float((internal - direct).abs().max())
    result = {
        k: query(model, internal, z, ask, k) for k in (*ACT, "adaptive", "neutral")
    }
    result["direct"] = query(model, direct, w, ask, "direct")
    return result, gap


def grade(words, truth, pred):
    last = words[:, -1] - 12
    agree = last // 2 == last % 2
    main, answer = pred["adaptive"]
    good = answer == truth
    rows = {}
    for mode, (act, decision) in pred.items():
        hit = decision == truth
        gap = 64 * (good.long() - hit.long()) - main.sign() + act.sign()
        if int(gap.sum()) != 64 * int(good.sum() - hit.sum()) - int(
            main.sign().sum() - act.sign().sum()
        ):
            raise ArithmeticError("bad charge")
        rows[mode] = {
            "hits": int(hit.sum()),
            "agreement": int((agree & hit).sum()),
            "disagreement": int((~agree & hit).sum()),
            "none": int((act == 0).sum()),
            "prior": int((act == 1).sum()),
            "clone": int((act == 2).sum()),
            "fixed": int((good & ~hit).sum()),
            "lost": int((hit & ~good).sum()),
            "action_diff": int((main != act).sum()),
            "units": int(gap.sum()),
            "max_unit": int(gap.max()),
        }
    return {"n": len(words), "agreement": int(agree.sum()), "metrics": rows}


def run(seed):
    stack = t.make(seed)
    model = learn(stack, seed + 10)
    result = {}
    for name, off, p in (("stable", 20, P), ("shift", 30, 1 - P)):
        words, device, y = draw(seed + off, N, p)
        pred, err = predict(stack, model, words, device.ask)
        result[name] = {"gap": err, **grade(words, y, pred)}
    return {"seed": seed, "p": model.p, "r": model.r, **result}


def summarize(rows):
    n = sum(row["n"] for row in rows)
    out = {}
    for k in rows[0]["metrics"]:
        z = [row["metrics"][k] for row in rows]
        v = {j: sum(a[j] for a in z) for j in z[0] if j != "max_unit"}
        v.update(
            net=(v["hits"] - (v["clone"] + v["prior"]) * COST) / n,
            leave_device=(v["units"] - max(i["max_unit"] for i in z)) / 64,
            leave_net=(v["units"] - max(i["units"] for i in z)) / 64,
        )
        out[k] = v
    return {
        "n": n,
        "agreement": sum(row["agreement"] for row in rows),
        "max_error": max(row["gap"] for row in rows),
        "metrics": out,
    }


if __name__ == "__main__":
    t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": {
                    k: summarize([r[k] for r in rows]) for k in ("stable", "shift")
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
