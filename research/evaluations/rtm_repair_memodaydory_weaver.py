"""WEAVER. Learn when to discount old reports using final interventions only."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_magpie as m
import torch

k = m.k
DT = k.DT
N = 512
SEEDS = range(1868101, 1868105)
HAZARDS = {"same": 1, "static": 0, "fast": 3}
MODES = ("sum", "fixed", "content")


class Data(NamedTuple):
    words: torch.Tensor
    truth: torch.Tensor
    changed: torch.Tensor


def generate(seed, hazard, start, n=N):
    rng = torch.Generator().manual_seed(seed)

    def draw(size, shape=(n, 8, 3)):
        return torch.randint(size, shape, generator=rng)

    flips = draw(8) < hazard
    flips[:, 0] = draw(2, (n, 3)).bool()
    latent = (1 - 2 * flips.long()).cumprod(1)
    source = draw(2)
    report = latent * (2 * (draw(8) < torch.where(source == 0, 7, 2)).long() - 1)
    code = 4 * torch.arange(3) + 2 * source + (report > 0).long()
    prefix = start + draw(8, (n, 1))
    noise = draw(12, (n, 12))
    return Data(
        torch.cat((prefix, code.flatten(1), noise), 1), latent[:, -1], flips[:, -1]
    )


def unpack(words):
    reports = words[:, 1:25].reshape(-1, 8, 3)
    return reports // 2 % 2, (2 * (reports % 2) - 1).to(DT)


def update(par, mode, j, s, z):
    a, b, g = par
    if mode == "sum":
        d = torch.ones_like(z)
    elif mode == "fixed":
        d = a[j].sigmoid()
    else:
        d = (a[j] + b[j] * z * s).sigmoid()
    return d * z + g[j] * s, d


def direct(par, mode, j, s):
    z = torch.zeros_like(s[:, 0])
    for src, report in zip(j.unbind(1), s.unbind(1), strict=True):
        z, _ = update(par, mode, src, report, z)
    return z


def learn(data, mode):
    j, s = unpack(data.words)
    labels = (data.truth.to(DT) + 1) / 2
    par = torch.zeros((3, 2), dtype=DT, requires_grad=True)
    opt = torch.optim.Adam([par], lr=0.05)
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        z = direct(par, mode, j, s)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, labels)
        loss.backward()
        opt.step()
    return par.detach()


def features(j, s):
    return (
        torch.stack([s * (j == a) for a in range(2)], -1)
        .transpose(1, 2)
        .reshape(-1, 16)
    )


def fit(data):
    j, s = unpack(data.words)
    y = data.truth.to(DT)
    # Estimate E[report * final truth | source] at zero and one lag.
    strength = []
    for a in range(2):
        mask = j[:, -1] == a
        strength.append((s[:, -1] * y)[mask].sum() / (mask.sum() + 2))
    rho = torch.stack(strength)
    prior_strength = rho[j[:, -2]]
    attenuation = (
        prior_strength * s[:, -2] * y
    ).sum() / prior_strength.square().sum().clamp_min(1e-12)
    hazard = float(((1 - attenuation) / 2).clamp(0, 0.5))
    x = features(j, s)
    mx, my = x.mean(0), y.mean()
    z = x - mx
    slope = torch.linalg.solve(
        z.T @ z + 1e-4 * torch.eye(16, dtype=DT), z.T @ (y.flatten() - my)
    )
    return (rho + 1) / 2, hazard, slope, my - mx @ slope


def bayes(j, s, prob, hazard):
    prior = torch.zeros_like(s[:, 0])
    for src, report in zip(j.unbind(1), s.unbind(1), strict=True):
        # Propagate the signed expectation and condition on the report.
        predicted = (1 - 2 * hazard) * prior
        value = (2 * prob[src] - 1) * report
        prior = (predicted + value) / (1 + predicted * value)
    return prior


def baselines(fitted, j, s, hazard):
    prob, rate, slope, bias = fitted
    return {
        "latest": s[:, -1] * (prob[j[:, -1]] - 0.5),
        "ridge": (features(j, s) @ slope + bias).reshape(-1, 3),
        "estimated": bayes(j, s, prob, rate),
        "oracle": bayes(j, s, torch.tensor([7 / 8, 1 / 4], dtype=DT), hazard),
    }


def remember(stack, words, idx, par, mode):
    cache = m.advance(stack, k.t.expand(stack.prev[0], len(words)), words[:, 0])
    cache = m.patch(cache, idx, torch.zeros((len(words), 3), dtype=DT))
    gate = {name: [0, 0.0] for name in ("supports", "conflicts", "empty")}
    for i, word in enumerate(words[:, 1:].T):
        z = m.slots(cache, idx) / m.STEP
        if i < 24:
            j = word // 2 % 2
            s = (2 * (word % 2) - 1).to(DT)
            c = i % 3
            if not bool((word // 4 == c).all()):
                raise ValueError("incorrect condition order")
            sign = par[2, j] * s * z[:, c]
            value, d = update(par, mode, j, s, z[:, c])
            for label, mask in (
                ("supports", sign > 0),
                ("conflicts", sign < 0),
                ("empty", sign == 0),
            ):
                gate[label][0] += int(mask.sum())
                gate[label][1] += float(d[mask].sum())
            z[:, c] = value
        cache = m.patch(m.advance(stack, cache, word), idx, z * m.STEP)
    return m.slots(cache, idx) / m.STEP, gate


def accuracy(z, data):
    p = m.classify(z)
    hit = p == data.truth
    return {
        **m.metrics(p, data.truth),
        "changed_hits": int(hit[data.changed].sum()),
        "stable_hits": int(hit[~data.changed].sum()),
    }


def difference(z, control, truth):
    a = m.classify(z) == truth
    b = m.classify(control) == truth
    return {
        "fix": int((a & ~b).sum()),
        "loss": int((b & ~a).sum()),
        "max_abs": m.gap(z, control),
    }


@torch.no_grad()
def evaluate(stack, idx, params, fitted, data, hazard):
    j, s = unpack(data.words)
    paths = {}
    gates = {}
    for name, p in params.items():
        paths[name], gates[name] = remember(stack, data.words, idx, p, name)
        paths[name + "_direct"] = direct(p, name, j, s)
    z = paths["content"]
    paths.update(reversed=-z, removed=torch.zeros_like(z))
    paths.update(baselines(fitted, j, s, hazard))
    return {
        "metrics": {name: accuracy(value, data) for name, value in paths.items()},
        "versus": {
            name: difference(z, value, data.truth) for name, value in paths.items()
        },
        "max_disagreement": {
            name: m.gap(paths[name], paths[name + "_direct"]) for name in MODES
        },
        "gates": gates,
        "changed": int(data.changed.sum()),
        "stable": int((~data.changed).sum()),
    }


def run(seed):
    stack = k.t.make(seed)
    training = generate(seed + 100, 1, 16)
    idx = m.choose(stack, training.words)
    params = {name: learn(training, name) for name in MODES}
    fitted = fit(training)
    rows = {
        name: evaluate(
            stack, idx, params, fitted, generate(seed + 200 + i * 100, h, 24), h / 8
        )
        for i, (name, h) in enumerate(HAZARDS.items())
    }
    return {
        "params": {name: p.tolist() for name, p in params.items()},
        "slots": idx.tolist(),
        "prob": fitted[0].tolist(),
        "rate": fitted[1],
        "rows": rows,
    }


def summarize(rows):
    totals = {}
    for metric in rows[0]["metrics"]:
        ms = [r["metrics"][metric] for r in rows]
        gaps = [r["versus"][metric] for r in rows]
        deltas = [v["fix"] - v["loss"] for v in gaps]
        totals[metric] = {
            name: sum(a[name] for a in ms)
            for name in ("hits", "joint", "changed_hits", "stable_hits")
        }
        totals[metric]["each"] = [
            sum(a) for a in zip(*(v["each"] for v in ms), strict=True)
        ]
        totals[metric]["fix"] = sum(v["fix"] for v in gaps)
        totals[metric]["loss"] = sum(v["loss"] for v in gaps)
        totals[metric]["leave_one"] = sum(deltas) - max(deltas)
    gate = {}
    for name in MODES:
        gate[name] = {}
        for phase in ("supports", "conflicts", "empty"):
            events = [r["gates"][name][phase] for r in rows]
            n = sum(z[0] for z in events)
            gate[name][phase] = sum(z[1] for z in events) / n if n else None
    return {
        "metrics": totals,
        "gate": gate,
        "changed": sum(r["changed"] for r in rows),
        "stable": sum(r["stable"] for r in rows),
        "max_disagreement": max(max(r["max_disagreement"].values()) for r in rows),
    }


if __name__ == "__main__":
    k.t.setup()
    cases = {seed: run(seed) for seed in SEEDS}
    summary = {
        h: summarize([data["rows"][h] for data in cases.values()]) for h in HAZARDS
    }
    print(
        json.dumps(
            {"cases": cases, "summary": summary}, sort_keys=True, allow_nan=False
        )
    )
