"""Learn a two-action rule from delayed feedback alone, then train its carrier.

The environment keeps hidden signs and action-dependent thresholds.
Neither action label is an environment truth during training.
"""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_orca as o
import torch
from torch.nn import functional as F

DT = o.DT
SIGNS = (-1, 1)
WIRES = tuple(product(SIGNS, SIGNS, (0, 1)))
ROLES = ("net", "log", "prefix", "init", "test", "suffix")


def audit(masters):
    plan = [{r: k + i for i, r in enumerate(ROLES)} for k in masters]
    seeds = [v for p in plan for v in p.values()]
    if len(set(seeds)) != len(seeds) or not all(2003001 <= v < 2004000 for v in seeds):
        raise ValueError("seed collision or range")
    return plan


def rng(seed):
    return torch.Generator().manual_seed(seed)


def signs(n, g):
    return 2 * torch.randint(2, (n,), generator=g) - 1


def address(*parts):
    return sum(((v > 0).long() << i) for i, v in enumerate(parts))


class Log(NamedTuple):
    reports: torch.Tensor
    a: torch.Tensor
    z: torch.Tensor
    b: torch.Tensor
    reward: torch.Tensor


def emit(action, key, latent, noise, k):
    if not (action.shape == key.shape and bool((action.abs() == 1).all())):
        raise ValueError("one action per row")
    return latent * torch.where(noise < torch.where(action == key, k, 16), 1, -1)


class World(NamedTuple):
    A: torch.Tensor
    B: torch.Tensor
    Z: torch.Tensor
    Y: torch.Tensor
    d: int
    noise: torch.Tensor

    def second_key(self, a):
        return self.B * self.Z * a**self.d

    def ask(self, a):
        return emit(a, self.A, self.Z, self.noise[:, 0], 29)

    def finish(self, a, b):
        return emit(b, self.second_key(a), self.Y, self.noise[:, 1], 30)


def sample(g, n, wire):
    s, t, d = wire
    A, B, Z, Y = (signs(n, g) for _ in range(4))
    noise = torch.randint(32, (n, 4), generator=g)
    reports = torch.stack((s * A, t * B), 1) * torch.where(
        noise[:, :2] < torch.tensor([26, 28]), 1, -1
    )
    return reports, World(A, B, Z, Y, d, noise[:, 2:])


def history(seed, n, wire):
    g = rng(seed)
    data, env = sample(g, n, wire)
    a, b = signs(n, g), signs(n, g)
    z = env.ask(a)
    return Log(data, a, z, b, env.finish(a, b) * env.Y)


def walsh():
    # Observable tuples run down rows. Columns are product masks.
    bits = torch.arange(32)
    values = 2 * ((bits[:, None] >> torch.arange(5)) & 1) - 1
    return torch.where(values[None, :, :] > 0, values[:, None, :], 1).prod(-1)


def estimate(log):
    i = address(*log.reports.T, log.a, log.z, log.b)
    counts = torch.bincount(i, minlength=32)
    hits = torch.zeros_like(counts).scatter_add_(0, i, log.reward)
    basis = walsh()
    effects = basis.T @ hits
    masks = sorted(range(1, 32), key=lambda m: (-abs(int(effects[m])), m))[:2]
    sparse = basis[:, masks] @ effects[masks] + effects[0]
    return (
        sparse.to(DT) / len(i),
        hits.to(DT) / counts.clamp(min=1),
        {str(m): int(effects[m]) for m in masks},
    )


def first(q, reports):
    # Maximize b, average z, maximize a. Ties favor the positive action.
    scores = q.reshape(2, 2, 2, 4).amax(0).mean(0)
    return o.b.classify((scores[1] - scores[0])[address(*reports.T)])


def second(q, reports, a, z):
    i = address(*reports.T, a, z)
    return o.b.classify(q[i + 16] - q[i])


def inputs(seed, lo, reports):
    return o.Inputs(
        lo + torch.randint(4, (len(reports),), generator=rng(seed)), reports.to(DT)
    )


def copy(initial, split):
    p = []
    for v in initial:
        if split and v is not initial.write:
            v = torch.cat([v[:1], v[1:].expand(4, *v.shape[1:])])
        p.append(v.detach().clone().requires_grad_())
    return o.Model(*p)


def routed(fit, h, word):
    if len(fit.right) == 2:
        return o.classify(fit, h, 1)
    i = word - 11
    v = torch.tanh(torch.bmm(o.b.augmented(h)[:, None], fit.left[i]).squeeze(1))
    return (o.b.augmented(v) * fit.right[i]).sum(1)


def learn(stack, initial, x, log, q, split, active):
    fit = copy(initial, split)
    opt = torch.optim.Adam(fit, lr=0.025)
    targets = (first(q, x.reports), second(q, x.reports, log.a, log.z))
    words = o.token(log.a, log.z)
    prefix = o.setup(stack, x)
    steps = o.prepare(stack, prefix, log.a, log.z)
    if not active:
        clean = o.training_hidden(stack, prefix[1], steps, None, slice(None))
    for step in range(128):
        j = step * 128 % len(words)
        idx = slice(j, j + 128)
        if active:
            h1, h2 = o.training_hidden(
                stack, prefix[1], steps, o.write(fit, x.reports[idx]), idx
            )
        else:
            h1, h2 = (v[idx] for v in clean)
        logits = (o.classify(fit, h1, 0), routed(fit, h2, words[idx]))
        loss = sum(
            F.softplus(-y[idx] * v).mean() for y, v in zip(targets, logits, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return o.Model(*(v.detach() for v in fit))


def act(stack, prefix, fit, x, ask, finish, mode):
    state = o.begin(prefix, fit, x.reports, "literal" if mode == "reset" else mode)
    p = o.tick(stack, fit, state, o.decision_token(len(x.prefix)), 0)
    a = o.b.classify(p.logit)
    z = ask(a)
    after = p.next
    if mode == "reset":
        after = o.tick(
            stack, fit, o.State(prefix, None), o.decision_token(len(a)), 0
        ).next
    word = o.token(a, z)
    r = o.tick(stack, fit, after, word, 1)
    r = r._replace(logit=routed(fit, r.h3, word))
    b = o.b.classify(r.logit)
    return o.Observation(a, z, b, finish(a, b)), (p, r)


def direct(q, reports, ask, finish):
    a = first(q, reports)
    z = ask(a)
    b = second(q, reports, a, z)
    return o.Observation(a, z, b, finish(a, b))


def evaluate(obs, env, wire, reports, q):
    # Truth and orientation enter only here, after all decisions.
    s, t, d = wire
    first_ok = env.A == obs.a
    second_ok = env.second_key(obs.a) == obs.b
    return {
        "first": first_ok,
        "second": second_ok,
        "both": first_ok & second_ok,
        "answer": obs.y == env.Y,
        "optimal_first": obs.a == s * reports[:, 0],
        "optimal_second": obs.b == t * reports[:, 1] * obs.z * obs.a**d,
        "mimic_first": obs.a == first(q, reports),
        "mimic_second": obs.b == second(q, reports, obs.a, obs.z),
    }


def grade(paths, env, wire, reports, q):
    flags = {k: evaluate(v, env, wire, reports, q) for k, v in paths.items()}
    ref = flags["split"]
    return {
        k: {
            key: {
                "hits": int(f.sum()),
                "fixed": int((ref[key] & ~f).sum()),
                "lost": int((~ref[key] & f).sum()),
            }
            for key, f in row.items()
        }
        for k, row in flags.items()
    }


def recovered(wire, learned):
    s, t, d = wire
    m = 26 + 4 * d
    return {k: (1 if v > 0 else -1 if v < 0 else 0) for k, v in learned.items()} == {
        str(m): t,
        str(m ^ 5): s * t,
    }


@torch.no_grad()
def test(stack, models, plan, wire, q, cell):
    reports, world = sample(rng(plan["test"]), 512, wire)
    x = inputs(plan["suffix"], 24, reports)
    prefix = o.setup(stack, x)
    paths = {}
    states = {}
    for name, arm, mode in (
        ("shared", "shared", "literal"),
        ("base", "base", "off"),
        ("split", "split", "literal"),
        ("removed", "split", "off"),
        ("invert", "split", "negate_b"),
        ("reset", "split", "reset"),
        ("transport", "split", "direct"),
    ):
        paths[name], states[name] = act(
            stack, prefix, models[arm], x, world.ask, world.finish, mode
        )
    for name, table in (("sparse", q), ("cell", cell)):
        paths[name] = direct(table, reports, world.ask, world.finish)
    error = max(
        item["maximum"]
        for a, b in zip(states["split"], states["transport"], strict=True)
        for item in o.difference(a, b).values()
    )
    different = sum(
        int((a != b).sum())
        for a, b in zip(paths["split"], paths["transport"], strict=True)
    )
    return {
        "metrics": grade(paths, world, wire, reports, q),
        "error": error,
        "different": different,
    }


def run(plan, wire):
    log = history(plan["log"], 4096, wire)
    q, cell, learned = estimate(log)
    x = inputs(plan["prefix"], 16, log.reports)
    stack = o.t.make(plan["net"])
    init = o.initialize(plan["init"])
    models = {
        name: learn(stack, init, x, log, q, name != "shared", name != "base")
        for name in ("shared", "split", "base")
    }
    return {
        "seeds": plan,
        "wire": wire,
        "effects_sum": learned,
        "support_and_sign": recovered(wire, learned),
        "parameters": {k: sum(v.numel() for v in f) for k, f in models.items()},
        **test(stack, models, plan, wire, q, cell),
    }


def summarize(rows):
    metrics = {}
    for k, record in rows[0]["metrics"].items():
        metrics[k] = {}
        for key in record:
            terms = [r["metrics"][k][key] for r in rows]
            gains = [t["fixed"] - t["lost"] for t in terms]
            metrics[k][key] = {j: sum(t[j] for t in terms) for j in terms[0]}
            metrics[k][key].update(
                leave_network=sum(gains) - max(gains),
                winning_nets=sum(g > 0 for g in gains),
            )
    return {
        "metrics": metrics,
        "n": len(rows) * 512,
        "verified_signs": sum(r["support_and_sign"] for r in rows),
        "max_error": max(r["error"] for r in rows),
        "expanded_ok": all(r["different"] == 0 and r["error"] <= o.TOL for r in rows),
        "improves_shared": all(
            metrics["shared"][g]["fixed"] > metrics["shared"][g]["lost"]
            for g in ("second", "answer")
        ),
        "passes_direct": all(
            metrics[c][g]["fixed"] > metrics[c][g]["lost"]
            and metrics[c][g]["leave_network"] > 0
            for c in ("sparse", "cell", "transport")
            for g in ("second", "answer")
        ),
    }


if __name__ == "__main__":
    plans = audit([2003001 + 100 * j for j in range(8)])
    o.t.setup()
    rows = [run(p, wire) for p, wire in zip(plans, WIRES, strict=True)]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize(rows),
                "per_network": {
                    "logged": 4096,
                    "test": 512,
                    "calls_per_event_per_path": 2,
                    "seed_count": len(ROLES),
                    "updates": 128,
                },
                "note": "Common latent draws for pairing. Each policy calls its own actions. Split readout adds parameters. Only one network per wiring.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
