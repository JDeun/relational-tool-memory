"""PERCH. Estimate the switching law using only selected & paid confirmations."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_dragonfly as d
import torch

DT = d.DT
TRUE = (3 / 128, 19 / 64)
SETS = {"mixed": TRUE, "single": (sum(TRUE) / 2,), "outside": (1 / 12, 1 / 5, 7 / 16)}
R = 11 / 16
COST = 3 / 16
SEEDS = range(1910101, 1910105)


class Run(NamedTuple):
    trace: torch.Tensor
    paid: torch.Tensor
    scores: torch.Tensor
    mass: torch.Tensor
    prior: torch.Tensor


class World:
    """Only the selected readings are exposed. Never feed back the hit signal."""

    def __init__(self, seed, n, t, rates):
        rng = torch.Generator().manual_seed(seed)

        def uniform(*shape):
            return torch.rand(shape, dtype=DT, generator=rng)

        hz = torch.tensor(rates, dtype=DT)[
            torch.randint(len(rates), (n,), generator=rng)
        ]

        def sign(cond):
            return 2 * cond.to(DT) - 1

        initial = sign(uniform(n, 1) < 0.5)
        self._truth = initial * sign(uniform(n, t) >= hz[:, None]).cumprod(1)
        self._report = self._truth * sign(uniform(n, t) < (1 + R) / 2)
        self.n = n
        self.t = t
        self.uniform = uniform(n, t)

    def buy(self, i, take):
        return torch.where(take, self._report[:, i], 0.0)

    def evaluate(self, runs):
        return compare(runs, self._truth)


def training(world):
    z = []
    for i in range(world.t):
        if i == 0:
            take = torch.ones(world.n, dtype=torch.bool)
        else:
            both = z[-2] * z[-1] if i >= 2 else 0 * z[-1]
            chance = torch.where(both > 0, 1 / 8, torch.where(both < 0, 7 / 8, 3 / 8))
            take = world.uniform[:, i] < chance
        z.append(world.buy(i, take))
    return torch.stack(z, 1)


def likelihood(z, h, k):
    # Action probabilities are fixed functions of past reports and therefore
    # cancel in comparisons. Unpaid steps still advance the hidden chain.
    w = z.new_full((len(z), len(h)), 1 / len(h))
    s = torch.zeros_like(w)
    total = z.new_zeros(())
    for v in z.T:
        b = k * v[:, None]
        w, s = w + b * s, (1 - 2 * h) * (s + b * w)
        c = w.sum(1, keepdim=True)
        total = total - c.log().mean()
        w, s = w / c, s / c
    return total / z.size(1)


def fit(z, known_k=None):
    v = torch.nn.Parameter(
        torch.tensor([-2.3, 0.3, 0.0] if known_k is None else [-1.4], dtype=DT)
    )
    opt = torch.optim.Adam([v], lr=0.075)

    def params():
        rates = 0.499 * torch.sigmoid(v[:2])
        k = 0.98 * torch.sigmoid(v[-1]) if known_k is None else known_k
        return rates, k

    for _ in range(112):
        opt.zero_grad(set_to_none=True)
        obj = likelihood(z, *params())
        obj.backward()
        opt.step()
    h, k = params()
    return h.detach().sort().values, float(k.detach()) if isinstance(
        k, torch.Tensor
    ) else k


def gate(m, k):
    return (k - m.abs()) / 2 > COST + 1e-12


def decision(m):
    return torch.where(m.abs() <= 1e-12, 0.0, m.sign())


def simulate(world, h, k, mode="moments", forced=None):
    # Track a signed mass or, independently, both latent signs.
    w = h.new_full((world.n, len(h)), 1 / len(h))
    s = torch.zeros_like(w)
    p, m = w / 2, w / 2
    tape = []
    out = []
    prior = []
    mask = []
    for i in range(world.t):
        if mode == "pair":
            w, s = p + m, p - m
        mu = s.sum(1)
        prior.append(torch.stack((w, s), -1))
        ask = gate(mu, k)
        if mode == "fixed":
            ask = torch.zeros_like(ask)
        if forced is not None:
            ask = forced[:, i]
        v = world.buy(i, ask)
        tape.append(v)
        mask.append(ask)
        b = v[:, None] * k
        if mode == "pair":
            pos = p * (1 + b)
            neg = m * (1 - b)
            z = (pos + neg).sum(1, keepdim=True)
            out.append((pos - neg).sum(1) / z[:, 0])
            p, m = ((1 - h) * pos + h * neg) / z, (h * pos + (1 - h) * neg) / z
            w = p + m
        elif mode == "fixed":
            out.append(torch.ones_like(mu))
        else:
            tw, ts = w + b * s, s + b * w
            normal = tw.sum(1, keepdim=True)
            out.append(ts.sum(1) / normal[:, 0])
            if mode == "recent":
                latest = torch.where(ask[:, None], b, s)
                s = (1 - 2 * h) * latest
            else:
                w, s = tw / normal, (1 - 2 * h) * ts / normal
    return Run(
        torch.stack(tape, 1),
        torch.stack(mask, 1),
        torch.stack(out, 1),
        w,
        torch.stack(prior, 1),
    )


def replay(run, h, k):
    b = run.trace * k
    raw = d.read(d.d.recurrent, d.parameters(b, h))
    y = d.decode(raw)
    if not bool(torch.isfinite(y).all()):
        raise ArithmeticError("nonfinite state")
    prior = y[:, :-1]
    mu = prior[..., 1].sum(-1)
    return {
        "prior_error": float((run.prior - prior).abs().max()),
        "mass_error": float((run.mass - y[:, -1, :, 0]).abs().max()),
        "actions": int((gate(mu, k) != run.paid).sum()),
        "answers": int(
            (decision((mu + b) / (1 + mu * b)) != decision(run.scores)).sum()
        ),
    }


def compare(runs, target):
    focus = runs["mix"]
    chosen = decision(focus.scores)
    good = torch.where(chosen == 0, 1, chosen) == target
    metrics = {}
    for name, report in runs.items():
        s = decision(report.scores)
        ok = torch.where(s == 0, 1, s) == target
        edge = (
            good.to(DT) - ok.to(DT) - COST * (focus.paid.to(DT) - report.paid.to(DT))
        ).sum(1)
        metrics[name] = {
            "hits": int(ok.sum()),
            "paid": int(report.paid.sum()),
            "net": float(ok.sum() - COST * report.paid.sum().double()),
            "defer": int((s == 0).sum()),
            "fixed": int((good & ~ok).sum()),
            "lost": int((ok & ~good).sum()),
            "brier": float(((report.scores - target) ** 2 / 4).mean()),
            "changed_actions": int((focus.paid != report.paid).sum()),
            "answered_differently": int((s != chosen).sum()),
            "max_gain": float(edge.max()),
            "won": int((edge > 0).sum()),
            "lost_streams": int((edge < 0).sum()),
        }
    return metrics


def test_case(world, one, two, k, actual):
    h = torch.cat((one, one, two))
    base = simulate(world, h, k)
    pair = simulate(world, h, k, "pair")
    runs = {
        "mix": base,
        "direct": pair,
        "one": simulate(world, one, k),
        "two": simulate(world, two, k),
        "one_fixed_actions": simulate(world, one, k, forced=base.paid),
        "two_fixed_actions": simulate(world, two, k, forced=base.paid),
        "oracle": simulate(world, torch.tensor(actual, dtype=DT), R),
        "fixed": simulate(world, one, k, "fixed"),
        "neutral": simulate(world, one.new_tensor([0.5]), k),
        "recent": simulate(world, one, k, "recent"),
    }
    return {
        "metrics": world.evaluate(runs),
        "mass_one": float(base.mass[:, :2].sum(1).mean()),
        "max_direct_error": float((pair.scores - base.scores).abs().max()),
        "replay": replay(base, h, k),
    }


def run(seed):
    z = training(World(seed, 384, 40, TRUE))
    h, k = fit(z)
    one, _ = fit(z, k)
    row = {
        "seed": seed,
        "paid": int(z.count_nonzero()),
        "one": float(one[0]),
        "two": h.tolist(),
        "k": k,
    }
    row["max_error"] = max(
        abs(k - R), *[abs(q - t) for q, t in zip(row["two"], TRUE, strict=True)]
    )
    for j, (name, actual) in enumerate(SETS.items(), 1):
        row[name] = test_case(World(seed + 100 * j, 192, 48, actual), one, h, k, actual)
    return row


def summary(rows, name):
    cases = [row[name] for row in rows]
    metrics = {}
    for label in cases[0]["metrics"]:
        arms = [v["metrics"][label] for v in cases]
        total = {
            k: sum(a[k] for a in arms)
            for k in arms[0]
            if k not in ("brier", "max_gain")
        }
        total["brier"] = sum(a["brier"] for a in arms) / len(arms)
        edge = [v["metrics"]["mix"]["net"] - v["metrics"][label]["net"] for v in cases]
        total["min_leave_stream"] = sum(edge) - max(a["max_gain"] for a in arms)
        total["min_leave_training"] = sum(edge) - max(edge)
        metrics[label] = total
    return {
        "metrics": metrics,
        "mass_one": sum(v["mass_one"] for v in cases) / len(cases),
        "max_direct_error": max(v["max_direct_error"] for v in cases),
        "replay": {
            k: (max if k.endswith("error") else sum)(v["replay"][k] for v in cases)
            for k in cases[0]["replay"]
        },
    }


if __name__ == "__main__":
    d.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": {s: summary(rows, s) for s in SETS}},
            sort_keys=True,
            allow_nan=False,
        )
    )
