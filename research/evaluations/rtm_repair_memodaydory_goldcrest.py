"""GOLDCREST. Can one conditional preactivation replace two feature rows?

No checkpoint, prompt or result of any private study is used. Modes differ
only in the externally supplied role. Fit and choice finish before evaluation.
The direct contraction uses the same learned vectors. It can bypass both
the Dory down projection and the edited residual, so it is a decision control,
not a way to answer a later question about the residual.
"""

import json
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture
from torch.nn import functional as F

D = torch.float64
SCALE = 1.5
ARMS = (
    "internal",
    "removed",
    "reversed",
    "both",
    "input",
    "l0",
    "inputParts",
    "l0Parts",
    "fold",
    "oracle",
)


class Sample(NamedTuple):
    signals: torch.Tensor
    h: torch.Tensor
    command: torch.Tensor
    result: torch.Tensor
    forced: torch.Tensor


def sample(net, axes, seed, n):
    g = torch.Generator().manual_seed(seed)
    signs = 2 * torch.randint(2, (n, 4), generator=g) - 1
    command, result = signs[:, :2], signs[:, 2:]
    x = torch.randn((n, 3, 8), dtype=D, generator=g)
    x[:, :2] += SCALE * command[:, :, None] * axes[0]
    x[:, 2] += SCALE * (result.double() @ axes[1:])
    forced = result.gather(1, (command > 0).long())
    return Sample(
        x, net.layer(x, 0), command.double(), result.double(), forced.double()
    )


def ridge(x, y):
    return torch.linalg.solve(x.T @ x + 0.1 * torch.eye(x.size(1), dtype=D), x.T @ y)


def select(h, role):
    return h[:, [role, 2]]


def joint(rows):
    a, b = F.normalize(rows, dim=-1).unbind(1)
    return torch.cat([a, b, (a[:, :, None] * b[:, None, :]).flatten(1)], dim=1) / (
        3**0.5
    )


def parts(h, train):
    cmd = ridge(h[:, :2].flatten(0, 1), train.command.flatten())
    responses = ridge(h[:, 2], train.result)
    return cmd, responses


def compose(signal, responses):
    off, on = responses.unbind(1)
    return ((1 - signal) * off + (1 + signal) * on) / 2


def direct(h, role, head):
    cmd, responses = head
    return compose((h[:, role] @ cmd).clamp(-1, 1), (h[:, 2] @ responses).clamp(-1, 1))


def oracle(x, role, axes):
    # Independent fair latent signs with orthogonal, known Gaussian means.
    source = torch.tanh(SCALE * (x[:, role] @ axes[0]))
    outcomes = torch.tanh(SCALE * (x[:, 2] @ axes[1:].T))
    return compose(source, outcomes)


def mlp(net, h):
    key = "model.layers.1."
    norms = net.norm(h) * net.w[key + "norm.weight"]
    return net.linear(key + "mixer.up_proj", norms)


def inject(raw, command, write):
    return raw + command[:, None] * write


def forward(net, h, raw, command, write):
    z = inject(raw, command, write)
    return h + net.linear("model.layers.1.mixer.down_proj", z.relu().square())


def contract(net, h, raw, command, write, read):
    key = "model.layers.1.mixer.down_proj"
    w = net.w[key + ".weight"].T @ read
    bias = net.w.get(key + ".bias")
    z = raw + torch.outer(command, write)
    return h @ read + z.clamp_min(0).pow(2) @ w + (0 if bias is None else bias @ read)


def two(net, h, role):
    rows = select(h, role)
    return joint(net.layer(net.layer(rows, 1), 2))


def posed(net, h, cmd):
    # Equal contributions from each forced training mode; no mode features as inputs.
    last = h[:, 2].repeat_interleave(2, 0)
    s = (h[:, :2].flatten(0, 1) @ cmd).clamp(-1, 1)
    return last, mlp(net, last), s


def learn(net, train, check, cmd):
    batch = posed(net, train.h, cmd)
    val = posed(net, check.h, cmd)
    axis = torch.zeros(13, dtype=D, requires_grad=True)
    read = torch.zeros(8, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([axis, read], lr=0.03)
    best = None
    for step in range(1, 161):
        opt.zero_grad()
        z = forward(net, *batch, axis) @ read
        loss = (z - train.forced.flatten()).square().mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("loss")
        loss.backward()
        opt.step()
        if not step % 20:
            with torch.no_grad():
                pred = forward(net, *val, axis) @ read
                hits = int(((pred > 0) == (check.forced.flatten() > 0)).sum())
                if best is None or hits > best[0]:
                    best = hits, step, axis.detach().clone(), read.detach().clone()
    return best[1:]


def regress(feature, train):
    return ridge(torch.cat([feature(m) for m in (0, 1)]), train.forced.T.flatten())


def fit(net, train, check):
    heads = {}
    for name, x in (("input", train.signals), ("l0", train.h)):
        heads[name] = regress(lambda r, x=x: joint(select(x, r)), train)
        heads[name + "Parts"] = parts(x, train)
    heads["both"] = regress(lambda r: two(net, train.h, r), train)
    heads["internal"] = learn(net, train, check, heads["l0Parts"][0])
    return heads


def same(a, b):
    return torch.equal(
        a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)
    )


@torch.no_grad()
def predict(net, heads, data, axes, role):
    # Score with one command only. The reversed control is another call.
    x, h = data.signals, data.h
    _, write, read = heads["internal"]
    signal = (h[:, role] @ heads["l0Parts"][0]).clamp(-1, 1)
    last = h[:, 2]
    raw = mlp(net, last)
    state = forward(net, last, raw, signal, write)
    out = {
        "internal": state @ read,
        "fold": contract(net, last, raw, signal, write, read),
        "removed": forward(net, last, raw, signal, torch.zeros_like(write)) @ read,
        "both": two(net, h, role) @ heads["both"],
        "oracle": oracle(x, role, axes),
    }
    for name, fields in (("input", x), ("l0", h)):
        out[name] = joint(select(fields, role)) @ heads[name]
        out[name + "Parts"] = direct(fields, role, heads[name + "Parts"])
    if not all(torch.isfinite(z).all() for z in out.values()):
        raise ArithmeticError("nonfinite prediction")
    return state, out


def measure(bits, target, baseline):
    right = bits == target
    core = baseline == target
    before = bits[:, 0] == target[:, 1]
    after = right[:, 1]
    return {
        "hits": int(right.sum()),
        "pairs": int(right.all(1).sum()),
        "corrected": int((~before & after).sum()),
        "lost": int((before & ~after).sum()),
        "fixOverArm": int((core & ~right).sum()),
        "lossOverArm": int((right & ~core).sum()),
        "changes": int((bits[:, 0] != bits[:, 1]).sum()),
    }


def trial(seed):
    cfg, w, _ = fixture(seed, rows=1, length=3)
    net = Dory(cfg, w, recurrent)
    rng = torch.Generator().manual_seed(seed + 400)
    axes = torch.linalg.qr(torch.randn((8, 3), dtype=D, generator=rng))[0].T
    heads = fit(
        net,
        sample(net, axes, seed + 100, 512),
        sample(net, axes, seed + 200, 128),
    )
    data = sample(net, axes, seed + 300, 512)
    base, p = predict(net, heads, data, axes, 0)
    changed, q = predict(net, heads, data, axes, 1)
    for role, initial, old in ((0, base, p), (1, changed, q)):
        state, replayed = predict(net, heads, data, axes, role)
        if not same(state, initial) or not all(
            same(replayed[k], v) for k, v in old.items()
        ):
            raise ArithmeticError("edit replay")
    bits = {k: torch.stack((p[k], q[k]), dim=1) > 0 for k in p}
    # A fresh forward with the opposite field tests a forced wrong routing.
    bits["reversed"] = (
        torch.stack(
            [predict(net, heads, data, axes, 1 - m)[1]["internal"] for m in (0, 1)],
            dim=1,
        )
        > 0
    )
    delta = max(float((t["internal"] - t["fold"]).abs().max()) for t in [p, q])
    if delta > 1e-9:
        raise ArithmeticError("contraction")
    measures = {k: measure(bits[k], data.forced > 0, bits["internal"]) for k in ARMS}
    return {
        "seed": seed,
        "step": heads["internal"][0],
        "arms": measures,
        "maxDelta": delta,
        "changedRows": int((base != changed).any(1).sum()),
        "differentBits": int((bits["internal"] != bits["fold"]).sum()),
        "replayed": True,
    }


def summary(trials):
    def total(name, key):
        return sum(t["arms"][name][key] for t in trials)

    out = {}
    for name in ARMS:
        row = {k: total(name, k) for k in trials[0]["arms"][name]}
        for metric in ("hits", "pairs"):
            diffs = [
                t["arms"]["internal"][metric] - t["arms"][name][metric] for t in trials
            ]
            row[metric + "MinLeave"] = sum(diffs) - max(diffs)
        out[name] = row
    return {
        "arms": out,
        "changedRows": sum(t["changedRows"] for t in trials),
        "maxDelta": max(t["maxDelta"] for t in trials),
        "differentBits": sum(t["differentBits"] for t in trials),
        "allReplayed": all(t["replayed"] for t in trials),
        "situations": 512 * len(trials),
        "decisions": 1024 * len(trials),
        "extraScalars": {
            "internal": 8 + 13 + 8,
            "foldPrecomputed": 8 + 13 + 8 + 13,
            "parts": 8 + 2 * 8,
            "primalKernel": 8 + 8 + 8 * 8,
        },
        "perModeUpDownRows": {
            "internal": [1, 1],
            "fold": [1, 0],
            "both": [2, 2],
            "l0": [0, 0],
        },
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trials = [trial(s) for s in range(3102001, 3102009)]
    print(
        json.dumps(
            {"trials": trials, "summary": summary(trials)},
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
