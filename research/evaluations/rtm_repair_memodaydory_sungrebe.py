"""SUNGREBE. Same examples, different update schedules and memory placement."""

import copy
import json
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

D = torch.float64
SEEDS = range(18101001, 18101009)
TEST = {
    "plain": (1 / 8, 0),
    "linked": (1 / 8, 0),
    "mismatch": (1 / 8, 1 / 2),
    "noisy": (1 / 4, 0),
}
TRAIN = ("adapter", "tune", "native", "late")


class Data(NamedTuple):
    x: torch.Tensor
    request: torch.Tensor
    marker: torch.Tensor
    report: torch.Tensor


def unit(seed):
    v = torch.randn(8, dtype=D, generator=torch.Generator().manual_seed(seed + 10000))
    return v / v.norm()


def draw(seed, n, axis, error=1 / 8, mismatch=0):
    # The task generator keeps both hidden execution and relation private.
    rng = torch.Generator().manual_seed(seed)

    def sign(shape, p=0.5):
        return 1 - 2 * (torch.rand(shape, generator=rng, dtype=D) < p).double()

    relation = sign((n, 2))
    request = (1 - 2 * (torch.arange(5) % 2)).double().expand(n, 2, 5)
    execution = sign(request.shape) * request
    marker = execution * relation[:, :, None] * sign(request.shape, error)
    report = execution * sign(request.shape, error)
    report = torch.where(sign(request.shape, mismatch) < 0, sign(request.shape), report)
    bits = sign((n, 2, 2))
    x = 1.25 * axis * bits[..., None] + torch.randn(n, 2, 2, 8, generator=rng, dtype=D)
    target = torch.where(relation > 0, bits[..., 1], bits[..., 0])
    return Data(x, request, marker, report), relation, (target > 0).double()


def damage(data):
    report = data.report.clone()
    report[:, 0, 0] *= -1
    return data._replace(report=report)


def counts(data):
    evidence = data.marker * data.report
    return torch.stack(((evidence > 0).sum(-1), (evidence < 0).sum(-1)), -1).double()


def belief(state, error=0.125, mismatch=0):
    corr = (1 - mismatch) * (1 - 2 * error) ** 2
    return ((state[..., 0] - state[..., 1]) * math.atanh(corr)).tanh()


def combine(pair, s):
    return (
        pair[..., 0, :] * (1 - s[..., None]) + pair[..., 1, :] * (1 + s[..., None])
    ) / 2


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(8, 16), nn.Tanh())
        self.memory = nn.Sequential(
            nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1), nn.Tanh()
        )
        self.head = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))

    def route(self, state):
        return self.memory(state).squeeze(-1)

    def read(self, x, s, mode="inside"):
        h = self.stem(x)
        if mode == "late":
            hidden = self.head(h).sigmoid()
            return combine(hidden, s).squeeze(-1), hidden
        if mode == "expanded":
            a = self.head[0](h)
            z = (a[:, :, 0] + a[:, :, 1] + s[..., None] * (a[:, :, 1] - a[:, :, 0])) / 2
            return self.head[2](z.tanh()).squeeze(-1).sigmoid(), z
        assert mode == "inside"
        code = combine(h, s)
        return self.head(code).squeeze(-1).sigmoid(), code


def training(seed, axis):
    # All methods consume the same examples, within-task order and batch count.
    return [
        [draw(seed + 100000 + 1000 * j, 128, axis) for j in range(start, stop)]
        for start, stop in ((0, 128), (128, 320))
    ]


def schedule(name):
    if name in ("adapter", "tune"):
        return [True] * 128 + [False] * 192
    return [True, False, True, False, False] * 64


def fit(initial, batches, name):
    net = copy.deepcopy(initial)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    streams = [iter(b) for b in batches]
    before = None
    updated = 0
    for j, plain in enumerate(schedule(name)):
        if name == "adapter" and j == 128:
            net.stem.requires_grad_(False)
            net.head.requires_grad_(False)
            before = copy.deepcopy(net)
        data, r, y = next(streams[int(not plain)])
        opt.zero_grad(set_to_none=True)
        s = r if plain else net.route(counts(data))
        pred, _ = net.read(data.x, s, "late" if name == "late" else "inside")
        loss = F.binary_cross_entropy(pred, y)
        loss.backward()
        updated += sum(p.numel() for p in net.parameters() if p.grad is not None)
        opt.step()
    if before is not None:
        for k, v in before.state_dict().items():
            if not k.startswith("memory."):
                assert torch.equal(v, net.state_dict()[k])
    return net.eval(), updated


def trace(net, data, mode):
    state = counts(data)
    gate = net.route(state)
    p, h = net.read(data.x, gate, mode)
    return (*data, state, gate, h, p, p > 0.5)


def revision(net, data, mode):
    bad = trace(net, damage(data), mode)
    clean = trace(net, data, mode)
    fixed = trace(net, damage(damage(data)), mode)
    withdrawn = trace(net, damage(data), mode)
    replay = trace(net, data, mode)
    for a, b in ((bad, withdrawn), (clean, fixed), (fixed, replay)):
        assert all(torch.equal(l, r) for l, r in zip(a, b, strict=True))
    assert torch.equal(bad[-1][:, 1], clean[-1][:, 1])
    return bad[-2], clean[-2], clean[-4]


def predict(models, data, error, mismatch, explicit=None):
    preds = {}
    before = {}
    gates = {}
    for name, net in models.items():
        mode = "late" if name == "late" else "inside"
        if explicit is not None:
            preds[name] = net.read(data.x, explicit, mode)[0]
        else:
            before[name], preds[name], gates[name] = revision(net, data, mode)
    if explicit is not None:
        return preds, before, 0.0
    state = counts(data)
    for label, s in (
        ("fixed", belief(state)),
        ("matched", belief(state, error, mismatch)),
        ("adapter_late", gates["adapter"]),
    ):
        preds[label] = models["adapter"].read(data.x, s, "late")[0]
    net = models["native"]
    s = gates["native"]
    for label, route, mode in (
        ("removed", 0 * s, "inside"),
        ("reverse", -s, "inside"),
        ("native_late", s, "late"),
        ("expanded", s, "expanded"),
    ):
        preds[label] = net.read(data.x, route, mode)[0]
    err = (preds["expanded"] - preds["native"]).abs().max().item()
    assert err < 1e-9 and torch.equal(preds["expanded"] > 0.5, preds["native"] > 0.5)
    return preds, before, err


def optimal(data, axis, error, mismatch):
    local = (2.5 * (data.x @ axis)).sigmoid()
    return combine(local.unsqueeze(-1), belief(counts(data), error, mismatch)).squeeze(
        -1
    )


def contrast(left, right, y):
    a = (left > 0.5) == y.bool()
    b = (right > 0.5) == y.bool()
    return {
        "fixed": int((~a & b).sum()),
        "lost": int((a & ~b).sum()),
        "pair_fixed": int((~a.all(1) & b.all(1)).sum()),
        "pair_lost": int((a.all(1) & ~b.all(1)).sum()),
    }


def grade(pred, before, y, err, candidate="native"):
    correct = {k: ((p > 0.5) == y.bool()).long().sum(1) for k, p in pred.items()}
    pairs = {k: (a == 2).long() for k, a in correct.items()}
    rows = {}
    for k, p in pred.items():
        rows[k] = {
            "correct": int(correct[k].sum()),
            "pairs": int(pairs[k].sum()),
            "brier": float((p - y).square().mean()),
            "vs_candidate": contrast(p, pred[candidate], y),
            "best_single": int((correct[candidate] - correct[k]).max()),
            "best_pair": int((pairs[candidate] - pairs[k]).max()),
        }
        if k in before:
            rows[k]["revision"] = contrast(before[k], p, y)
    return {"n": y.numel(), "arms": rows, "max_error": err}


def wiring(seed):
    torch.manual_seed(seed)
    axis = unit(seed)
    initial = Reader().double()
    batches = training(seed, axis)
    models = {}
    costs = {}
    for name in TRAIN:
        net, updates = fit(initial, batches, name)
        models[name] = net
        costs[name] = {
            "parameters": sum(p.numel() for p in net.parameters()),
            "scalar_updates": updates,
            "final_trainable": sum(
                p.numel() for p in net.parameters() if p.requires_grad
            ),
        }
    assert len({r["parameters"] for r in costs.values()}) == 1
    rows = {}
    with torch.no_grad():
        for j, (name, (e, b)) in enumerate(TEST.items()):
            data, r, y = draw(seed + 500000 + j * 1000, 2048, axis, e, b)
            pred, before, err = predict(
                models, data, e, b, r if name == "plain" else None
            )
            if name != "plain":
                pred["ideal"] = optimal(data, axis, e, b)
            rows[name] = grade(pred, before, y, err)
    return {"seed": seed, "costs": costs, "rows": rows}


def summary(rows, candidate="native"):
    result = {}
    for k in rows[0]["arms"]:
        parts = [r["arms"][k] for r in rows]

        def compare(metric, tag, k=k, parts=parts):
            deltas = [r["arms"][candidate][metric] - r["arms"][k][metric] for r in rows]
            return {
                "delta": sum(deltas),
                "min_leave_wiring": sum(deltas) - max(deltas),
                "min_leave_tool": sum(deltas) - max(p[tag] for p in parts),
                "wins": sum(d > 0 for d in deltas),
            }

        result[k] = {
            "correct": sum(p["correct"] for p in parts),
            "pairs": sum(p["pairs"] for p in parts),
            "brier": sum(p["brier"] for p in parts) / len(parts),
            "single": compare("correct", "best_single"),
            "pair": compare("pairs", "best_pair"),
        }
        for name in ("vs_candidate", "revision"):
            if name in parts[0]:
                result[k][name] = {
                    m: sum(p[name][m] for p in parts) for m in parts[0][name]
                }
    return {
        "n": sum(r["n"] for r in rows),
        "arms": result,
        "max_error": max(r["max_error"] for r in rows),
    }


def robust(row, k):
    return all(
        row["arms"][k][t][m] > 0
        for t in ("single", "pair")
        for m in ("min_leave_wiring", "min_leave_tool")
    )


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    results = {name: summary([w["rows"][name] for w in wires]) for name in TEST}
    plain = results["plain"]
    keep = (
        plain["arms"]["adapter"]["correct"] - plain["arms"]["native"]["correct"]
        <= 0.005 * plain["n"]
    )
    gates = {
        k: all(robust(results[name], k) for name in TEST if name != "plain")
        for k in results["linked"]["arms"]
        if k not in ("native", "ideal")
    }
    candidate = keep and gates["adapter"] and gates["tune"]
    return {
        "wires": wires,
        "test": results,
        "preserved": keep,
        "candidate": candidate,
        "beats": gates,
        "passes": candidate and all(gates.values()),
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
