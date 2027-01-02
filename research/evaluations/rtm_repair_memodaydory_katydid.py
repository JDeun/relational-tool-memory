"""KATYDID. Fit a hidden switch mixture from checked probes without group labels."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_dragonfly as a
import rtm_repair_memodaydory_hornet as h
import torch

DT = a.DT
SEEDS = range(1900101, 1900105)
NORMAL = (1 / 80, 1 / 4)
SHIFT = (1 / 16, 7 / 16)
R = 7 / 8
C = 11 / 16
STEPS = 128


class Trials(NamedTuple):
    reports: torch.Tensor
    feedback: torch.Tensor
    y: torch.Tensor


class Model(NamedTuple):
    rates: torch.Tensor
    kappa: float
    rel: float


def devices(seed, n, length, rates):
    rng = torch.Generator().manual_seed(seed)
    hz = torch.tensor(rates, dtype=DT)[torch.randint(2, (n,), generator=rng)]
    start = h.sign(rng, torch.full((n, 1), 0.5, dtype=DT))
    groups = start * h.sign(rng, 1 - hz[:, None].expand(n, length)).cumprod(1)
    theta = h.sign(rng, (1 + C * groups) / 2)
    return rng, theta


def train_data(seed):
    rng, theta = devices(seed, 384, 32, NORMAL)
    # Only the reports and outcomes of interventions are returned.
    return h.observe(rng, theta, R)


def features(ids):
    left = 2 * (ids // 2) - 1
    right = 2 * (ids % 2) - 1
    return (left + right).to(DT) / 2, (left - right).to(DT) / 2


def fresh(seed, rates):
    rng, theta = devices(seed, 256, 48, rates)
    report, y = h.observe(rng, theta, R)
    probe, outcome = h.observe(rng, theta[:, :-1], R)
    return Trials(report, features(probe)[1] * outcome, y)


def loss(e, hz, gain):
    # The probability of a zero response is constant. For nonzero e the
    # likelihood is (1+gain*e*group)/4. Projective normalization yields
    # the exact conditional likelihood ratio at each observation.
    w = e.new_full((len(e), len(hz)), 1 / len(hz))
    s = torch.zeros_like(w)
    result = e.new_zeros(())
    for observed in e.T:
        b = observed[:, None] * gain
        w, s = w + b * s, (1 - 2 * hz) * (s + b * w)
        norm = w.sum(1, keepdim=True)
        result = result - norm.log().mean()
        w, s = w / norm, s / norm
    return result / e.size(1)


def fit(dataset, components):
    codes, outcome = dataset
    same, diff = features(codes)
    e = diff * outcome
    rel = float((2 * same * outcome).mean().clamp(0.0, 0.99))
    if components not in (1, 2):
        raise ValueError("component count")
    v = torch.nn.Parameter(
        torch.tensor([-1.0, 0.0] if components == 1 else [-2.5, 0.5, 0.0], dtype=DT)
    )
    opt = torch.optim.Adam([v], lr=0.075)

    def params():
        return 0.499 * v[:-1].sigmoid(), 0.95 * v[-1].sigmoid()

    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        objective = loss(e, *params())
        objective.backward()
        opt.step()
    rates, kappa = params()
    return Model(rates.detach().sort().values, float(kappa.detach()), rel)


def four(model):
    return model.rates.repeat_interleave(4 // len(model.rates))


def terms(model, x, e):
    same, diff = features(x)
    return torch.stack((same * model.rel, diff * model.kappa), -1), model.kappa * e


def direct(model, x, e):
    z, b = terms(model, x, e)
    return (z[:, :, None, :] * a.reference(b, four(model))).sum((-1, -2))


def scan(model, x, e):
    z, b = terms(model, x, e)
    params = a.parameters(b, four(model))
    query = a.A * torch.cat([z, torch.zeros_like(z[:, :, :1])], -1)
    q = query[:, :, None].expand(-1, -1, 2, -1)
    return a.d.recurrent(q, *params)[:, :, :, 0].sum(-1)


def predict(models, x, e, actual):
    one, two = models
    oracle = Model(torch.tensor(actual, dtype=DT), R * C, R)
    z, b = terms(two, x, e)
    latest = torch.cat((torch.zeros_like(b[:, :1]), b * (1 - 2 * two.rates.mean())), 1)
    raw = scan(two, x, e)
    centers = direct(two, x, e)
    scores = {
        "two": centers,
        "one": direct(one, x, e),
        "fixed": (2 * (x // 2) - 1).to(DT),
        "recent": z[:, :, 0] + z[:, :, 1] * latest,
        "oracle": direct(oracle, x, e),
    }
    return scores, raw


def grade(scores, raw, target):
    same = (scores["two"] >= 0) == (target > 0)
    out = {}
    for name, m in scores.items():
        hits = (m >= 0) == (target > 0)
        out[name] = {
            "hits": int(hits.sum()),
            "fixed": int((same & ~hits).sum()),
            "lost": int((~same & hits).sum()),
            "max_advantage": int((same.long() - hits.long()).sum(1).max()),
        }
        if name != "fixed":
            out[name]["brier"] = float(((target - m).square() / 4).mean())
    # Only sign is identified by the raw single Dory read. Probabilities
    # above use the normalized direct equivalent.
    return {
        "metrics": out,
        "internal_hits": int(((raw >= 0) == (target > 0)).sum()),
        "mismatch": int(((raw >= 0) != (scores["two"] >= 0)).sum()),
    }


def run(seed):
    data = train_data(seed)
    models = [fit(data, j) for j in (1, 2)]
    result = {
        "seed": seed,
        "fit": [
            {"rates": z.rates.tolist(), "kappa": z.kappa, "rel": z.rel} for z in models
        ],
    }
    for key, offset, rate in (("matched", 100, NORMAL), ("shift", 200, SHIFT)):
        trial = fresh(seed + offset, rate)
        scores, raw = predict(models, trial.reports, trial.feedback, rate)
        result[key] = grade(scores, raw, trial.y)
    return result


def summary(rows, case):
    parts = [z[case] for z in rows]
    out = {}
    for k in parts[0]["metrics"]:
        items = [p["metrics"][k] for p in parts]
        total = {key: sum(z[key] for z in items) for key in ("hits", "fixed", "lost")}
        gaps = [z["fixed"] - z["lost"] for z in items]
        total["min_leave_stream"] = sum(gaps) - max(z["max_advantage"] for z in items)
        total["min_leave_model"] = sum(gaps) - max(gaps)
        if "brier" in items[0]:
            total["brier"] = sum(z["brier"] for z in items) / len(items)
        out[k] = total
    return {
        "metrics": out,
        "internal_hits": sum(z["internal_hits"] for z in parts),
        "mismatch": sum(z["mismatch"] for z in parts),
    }


if __name__ == "__main__":
    a.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": {key: summary(rows, key) for key in ("matched", "shift")},
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
