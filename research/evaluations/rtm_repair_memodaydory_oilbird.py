"""OILBIRD. Is the gain from retaining event types, or retraining the model?"""

import copy
import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_sungrebe as s
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = range(18101301, 18101309)
TEST = {
    "plain": (0, 0.125),
    "usual": (0, 0.125),
    "inverted": (1, 0.125),
    "broken": (2, 0.125),
    "noisy": (0, 0.25),
}
VARIANTS = (
    "adapter",
    "tune",
    "native",
    "late",
    "frozen_late",
    "pool_adapter",
    "pool_native",
)
FROZEN = ("adapter", "frozen_late", "pool_adapter")
LATE = ("late", "frozen_late")
D = s.D


class Record(NamedTuple):
    x: torch.Tensor
    request: torch.Tensor
    marker: torch.Tensor
    report: torch.Tensor
    kind: torch.Tensor


def draw(seed, n, axis, major, error, length):
    rng = torch.Generator().manual_seed(seed)

    def sign(shape, p=0.5):
        return 1 - 2 * (torch.rand(shape, generator=rng, dtype=D) < p).double()

    r = sign((n, 2))
    request = (1 - 2 * (torch.arange(length) % 2)).double().expand(n, 2, length)
    h = request * sign(request.shape)
    marker = h * r[..., None] * sign(request.shape, error)
    kind = torch.randint(4, h.shape, generator=rng)
    kind = torch.where(kind == 3, major, kind)
    raw = torch.where(kind == 2, sign(h.shape), torch.where(kind == 1, -h, h))
    report = raw * sign(h.shape, error)
    bits = sign((n, 2, 2))
    x = 1.25 * axis * bits[..., None] + torch.randn(n, 2, 2, 8, generator=rng, dtype=D)
    target = torch.where(r > 0, bits[..., 1], bits[..., 0])
    return Record(x, request, marker, report, kind), r, (target > 0).double()


def accumulate(data):
    evidence = data.marker * data.report
    return evidence.new_zeros(*evidence.shape[:-1], 3).scatter_add_(
        -1, data.kind, evidence
    )


def pool(state):
    return (state.sum(-1, keepdim=True) / 3).expand_as(state)


def posterior(state, error):
    return ((state[..., 0] - state[..., 1]) * math.atanh((1 - 2 * error) ** 2)).tanh()


def setup(seed):
    torch.manual_seed(seed)
    model = s.Reader().double()
    model.memory = nn.Sequential(nn.Linear(3, 1, bias=False), nn.Tanh()).double()
    nn.init.zeros_(model.memory[0].weight)
    return model


def batches(seed, axis):
    def batch(j):
        data, r, y = draw(seed + 100000 + 1000 * j, 128, axis, 0, 0.125, 5)
        return data.x, accumulate(data), r, y

    return [
        [batch(j) for j in range(start, stop)] for start, stop in ((0, 128), (128, 320))
    ]


def fit(initial, examples, name):
    model = copy.deepcopy(initial)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    streams = [iter(b) for b in examples]
    schedule = s.schedule(
        "adapter" if name in FROZEN else "tune" if name == "tune" else "native"
    )
    before = None
    updates = 0
    for j, plain in enumerate(schedule):
        if name in FROZEN and j == 128:
            model.stem.requires_grad_(False)
            model.head.requires_grad_(False)
            before = copy.deepcopy(model)
        x, state, r, y = next(streams[int(not plain)])
        opt.zero_grad(set_to_none=True)
        gate = (
            r
            if plain
            else model.route(pool(state) if name.startswith("pool") else state)
        )
        pred, _ = model.read(x, gate, "late" if name in LATE else "inside")
        F.binary_cross_entropy(pred, y).backward()
        updates += sum(p.numel() for p in model.parameters() if p.grad is not None)
        opt.step()
    if before:
        for k, value in before.state_dict().items():
            if not k.startswith("memory."):
                assert torch.equal(value, model.state_dict()[k])
    return model.eval(), {
        "parameters": sum(p.numel() for p in model.parameters()),
        "scalar_updates": updates,
        "final_trainable": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "coefficients": model.memory[0].weight.detach().flatten().tolist(),
    }


def trace(net, data, name):
    state = accumulate(data)
    state = pool(state) if name.startswith("pool") else state
    route = net.route(state)
    pred, hidden = net.read(data.x, route, "late" if name in LATE else "inside")
    return (*data, state, route, hidden, pred, pred > 0.5)


def predict(models, data, error, plain):
    arms = {}
    old = {}
    routes = {}
    for name, net in models.items():
        if plain is not None:
            arms[name] = net.read(data.x, plain, "late" if name in LATE else "inside")[
                0
            ]
            continue
        wrong = trace(net, s.damage(data), name)
        ref = trace(net, data, name)
        fixed = trace(net, s.damage(s.damage(data)), name)
        undone = trace(net, s.damage(data), name)
        again = trace(net, data, name)
        for a, b in ((wrong, undone), (ref, fixed), (ref, again)):
            assert all(torch.equal(l, r) for l, r in zip(a, b, strict=True))
        assert torch.equal(wrong[-1][:, 1], fixed[-1][:, 1])
        old[name] = wrong[-2]
        arms[name] = fixed[-2]
        routes[name] = fixed[-4]
    if plain is not None:
        return arms, old, 0.0
    state = accumulate(data)
    for name, gate in (
        ("matched", posterior(state, error)),
        ("fixed", posterior(state, 0.125)),
        ("adapter_late", routes["adapter"]),
        ("shared_late", routes["native"]),
    ):
        arms[name] = models["adapter"].read(data.x, gate, "late")[0]
    g = routes["native"]
    for label, gate, mode in (
        ("removed", 0 * g, "inside"),
        ("reverse", -g, "inside"),
        ("expanded", g, "expanded"),
        ("native_late", g, "late"),
    ):
        arms[label] = models["native"].read(data.x, gate, mode)[0]
    err = (arms["native"] - arms["expanded"]).abs().max().item()
    assert err < 1e-9 and torch.equal(arms["native"] > 0.5, arms["expanded"] > 0.5)
    return arms, old, err


def wiring(seed, length):
    axis = s.unit(seed)
    initial = setup(seed)
    data = batches(seed, axis)
    models = {}
    costs = {}
    for name in VARIANTS:
        models[name], costs[name] = fit(initial, data, name)
    assert len({v["parameters"] for v in costs.values()}) == 1
    rows = {}
    grouped = {}
    with torch.no_grad():
        for j, (name, (major, error)) in enumerate(TEST.items()):
            event, r, y = draw(
                seed + 500000 + 1000 * j, 2048, axis, major, error, length
            )
            pred, old, err = predict(
                models, event, error, r if name == "plain" else None
            )
            if name != "plain":
                local = (2.5 * (event.x @ axis)).sigmoid()
                pred["ideal"] = s.combine(
                    local.unsqueeze(-1), posterior(accumulate(event), error)
                ).squeeze(-1)
            rows[name] = s.grade(pred, old, y, err)
            grouped[name] = s.grade(
                {k: pred[k] for k in ("adapter", "pool_adapter")}, {}, y, err, "adapter"
            )
    return {"seed": seed, "rows": rows, "adapter_test": grouped, "costs": costs}


def study(seeds=SEEDS, length=5):
    wires = [wiring(seed, length) for seed in seeds]
    rows = {name: s.summary([w["rows"][name] for w in wires]) for name in TEST}
    group = {
        name: s.summary([w["adapter_test"][name] for w in wires], "adapter")
        for name in TEST
    }
    gate = {
        k: all(s.robust(rows[name], k) for name in TEST if name != "plain")
        for k in rows["usual"]["arms"]
        if k not in ("native", "ideal")
    }
    same = all(
        s.robust(group[name], "pool_adapter") for name in TEST if name != "plain"
    )
    plain = rows["plain"]
    keep = (
        plain["arms"]["adapter"]["correct"] - plain["arms"]["native"]["correct"]
        <= 0.005 * plain["n"]
    )
    return {
        "wires": wires,
        "length": length,
        "test": rows,
        "beats": gate,
        "adapter_test": group,
        "preserved": keep,
        "candidate": keep and gate["adapter"] and gate["tune"],
        "structure": {"adapter": same, "native": gate["pool_native"]},
        "restored": True,
        "passes": keep and all(gate.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
