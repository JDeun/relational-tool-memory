"""GREYBACK. A learned conditional projection with a certificate for future edits."""

import json
import math

import rtm_repair_memodaydory_leaftosser as l
import torch
from torch.nn.functional import normalize

SEEDS = range(35101001, 35101009)
D = torch.float64
MODES = ("independent", "copy", "inverse", "blind")
KEYS = ("frozen", "joint", "native")


def bits(n, g):
    return 2 * torch.randint(2, (n,), generator=g).double() - 1


def sample(g, u, v, side):
    y = bits(len(side), g)
    return y[:, None] * (u + side[:, None] * v) + torch.randn(
        (len(y), 16), generator=g, dtype=D
    ), y


def train(g, u, v):
    x, f = sample(g, u, v, torch.zeros(1024, dtype=D))
    a = (x * f[:, None]).sum(0)
    side = bits(2048, g)
    r, y = sample(g, u, v, side)
    b = (r * y[:, None]).sum(0)
    c = (r * (side * y)[:, None]).sum(0)
    models = {}
    for k, h in zip(KEYS, (a, a + b, b), strict=True):
        first = normalize(h, dim=0)
        other = 2 * normalize(c - first * (first @ c), dim=0)
        models[k] = (first, other)
    return models


def posterior(record, mode):
    if mode == "blind":
        return torch.zeros_like(record[:, 0])
    if mode == "copy":
        return record[:, 0] / 2
    votes = record.sum(1)
    if mode == "inverse":
        votes = votes - 2 * record[:, 0]
    return (votes * math.log(3) / 2).tanh()


def controls(g, truth, mode):
    p = 0.5 if mode == "blind" else 0.75
    reports = truth[:, None] * torch.where(
        torch.rand((len(truth), 3), generator=g, dtype=D) < p, 1, -1
    )
    if mode == "copy":
        reports = reports[:, 0:1].repeat(1, 3)
    if mode == "inverse":
        reports[:, 0] *= -1
    changed = reports.clone()
    if mode == "copy":
        changed *= -1
    else:
        changed[:, 0] *= -1
    return reports, changed


def project(x, model, clean, dirty, naive):
    a, b = model
    t = x @ a
    base = t.tanh()
    old = base.abs() <= dirty.abs()
    new = base.abs() <= clean.abs()
    mask = old | new
    z = torch.zeros_like(t)
    z[mask] = x[mask] @ b
    full = x @ b

    def predict(lamb, axis):
        return base + lamb * axis.tanh() > 0

    raw = base > 0
    written = predict(dirty, z)
    full_clean = predict(clean, full)
    full_dirty = predict(dirty, full)
    on_demand = []
    for lam, keep in ((dirty, old), (clean, new)):
        score = base.clone()
        score[keep] += lam[keep] * (x[keep] @ b).tanh()
        on_demand.append(score > 0)
    assert torch.equal(on_demand[0], full_dirty) and torch.equal(
        on_demand[1], full_clean
    )
    for lam, ref in (
        (dirty, full_dirty),
        (clean, full_clean),
        (dirty, full_dirty),
        (clean, full_clean),
    ):
        result = predict(lam, z)
        explicit = (1 + lam) * torch.sinh(t + full) + (1 - lam) * torch.sinh(
            t - full
        ) > 0
        assert torch.equal(result, ref) and torch.equal(result, explicit)
    assert torch.equal(written, full_dirty)
    counts = {
        "cache": int(mask.sum()),
        "old": int(old.sum()),
        "new": int(new.sum()),
        "extra": int((new & ~old).sum()),
        "changed": int((full_clean != full_dirty).sum()),
    }
    return counts, {
        "gate": predict(clean, z),
        "direct": explicit,
        "all": full_clean,
        "naive": predict(naive, full),
        "linear": t + clean * full > 0,
        "none": raw,
        "inverted": predict(-clean, full),
        "dirty": written,
    }


def trial(g, u, v, models, mode):
    side = bits(1024, g)
    rec, bad = controls(g, side, mode)
    x, y = sample(g, u, v, side.repeat_interleave(2))
    args = [
        posterior(h, k).repeat_interleave(2)
        for h, k in ((rec, mode), (bad, mode), (rec, "independent"))
    ]
    branches = {k: project(x, model, *args) for k, model in models.items()}
    other = {k: z[1]["gate"] for k, z in branches.items()}
    out = {}
    for k, (counts, arms) in branches.items():
        pred = arms["gate"].view(-1, 2)
        out[k] = {
            **counts,
            "arms": {
                key: l.counts(pred, val.view(-1, 2), (y > 0).view(-1, 2))
                for key, val in {**arms, **other}.items()
            },
        }
    return out


@torch.inference_mode()
def wiring(seed):
    g = torch.Generator().manual_seed(seed)
    u, b = torch.linalg.qr(torch.randn((16, 2), generator=g, dtype=D)).Q.T
    v = 2 * b
    models = train(g, u, v)
    x, y = sample(g, u, v, torch.zeros(1024, dtype=D))
    base = models["frozen"][0]
    general = x @ base > 0
    for _, other in models.values():
        pred = project(x, (base, other), *[torch.zeros_like(y)] * 3)[1]["gate"]
        assert torch.equal(pred, general)
    return {
        "seed": seed,
        "general": int((general == (y > 0)).sum()),
        "test": {k: trial(g, u, v, models, k) for k in MODES},
    }


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {}
    for key in KEYS:
        rows = {}
        for mode in MODES:
            group = [w["test"][mode][key] for w in wires]
            row = {
                a: sum(v[a] for v in group)
                for a in ("cache", "old", "new", "extra", "changed")
            }
            assert row["cache"] == row["old"] + row["extra"]
            row["arms"] = l.reduce([v["arms"] for v in group])
            rows[mode] = row
        wins = {
            name: all(l.wins(rows[mode]["arms"], name) for mode in MODES[:-1])
            for name in rows["copy"]["arms"]
        }
        test[key] = {
            "rows": rows,
            "wins": wins,
            "best": all(wins[k] for k in KEYS if k != key),
            "saving": all(
                v["cache"] <= 0.90 * len(wires) * 2048 for v in rows.values()
            ),
        }
    return {
        "wires": wires,
        "test": test,
        "general": sum(w["general"] for w in wires),
        "restored": True,
        "preserved": True,
        "candidate": test["frozen"]["wins"]["direct"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
