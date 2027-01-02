"""COPPER. Learn when to read, then integrate all cues under three noise laws.

The oracle specifies the desired route, not correctness on downstream tasks.
Each of 80 histories has equal mass and an independent fair routing bit.
"""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_granite as g
import torch

SEEDS = (1692101, 1692102, 1692103)
RATES = {"1/32": 1, "1/2": 16, "31/32": 31}
DT = g.f.u.DT


def code(cues):
    """Binary order from the first column (most significant) to the last."""
    return cues.long() @ (2 ** torch.arange(cues.shape[1] - 1, -1, -1))


def posterior(cues, need):
    totals = torch.bincount(
        2 * code(cues) + need.long(), minlength=2 ** (cues.size(1) + 1)
    )
    paired = totals.reshape(-1, 2).to(DT) + 1
    return paired[:, 1] / paired.sum(1)


def learn(seed):
    rng = torch.Generator().manual_seed(seed * 100 + 41)
    sample = torch.rand(8192, 4, generator=rng, dtype=DT)
    need = sample[:, 0] < 0.5
    errors = sample[:, 1:] < torch.tensor([1 / 8, 1 / 4, 1 / 32], dtype=DT)
    cues = need[:, None] ^ errors
    return {name: posterior(cues[:, :n], need) for name, n in (("all", 3), ("two", 2))}


def panel(n):
    labels = torch.arange(16).repeat(n)
    bits = ((labels[:, None] >> torch.arange(3, -1, -1)) & 1).bool()
    return torch.arange(n).repeat_interleave(16), bits[:, 0], bits[:, 1:]


def weights(need, cues, r):
    # Integer masses. Sum is 2*8*4*32 per history.
    good = torch.tensor([7, 3, 32 - r])
    bad = torch.tensor([1, 1, r])
    w = torch.where(need[:, None] ^ cues, bad, good).prod(1)
    if int(w.sum()) != 128 * len(need):
        raise ArithmeticError("mass")
    return w


def masks(probs, need, cues):
    return {
        "oracle": need,
        "all": probs["all"][code(cues)] > 0.5,
        "two": probs["two"][code(cues[:, :2])] > 0.5,
        "always": torch.ones_like(need),
        "never": torch.zeros_like(need),
    }


def rate(w, flags):
    return int(w[flags].sum()) / int(w.sum())


def routing(w, mask, need):
    return {
        "choice": rate(w, mask),
        "fp": rate(w[~need], mask[~need]),
        "fn": rate(w[need], ~mask[need]),
        "loss": rate(w, mask ^ need),
    }


def changes(w, hidden, scores, reference, ref_scores):
    bits = (scores >= 0.5) ^ (ref_scores >= 0.5)
    err = g.s.differences(hidden, reference)
    return {
        "hidden": rate(w, err > g.s.TOL),
        "now": rate(w, bits[:, 0]),
        "next": rate(w, bits[:, 1]),
        "bit": int(w @ bits.long().sum(1)) / (2 * int(w.sum())),
        "pair": rate(w, bits.any(1)),
        "mse": float(w.to(DT) @ (hidden - reference).square().mean(1)) / int(w.sum()),
    }


def evaluate(a, site, t, x, routes, base, mass):
    def effect(i):
        return g.f.effects(x[i], t)

    plain = g.f.j.head(base.hidden, t)
    oracle = g.run(a, site, routes["oracle"], effect, "matrix")
    target = g.f.j.head(oracle.hidden, t)
    out = {}
    for name, mask in routes.items():
        result = oracle if name == "oracle" else g.run(a, site, mask, effect, "matrix")
        direct = g.run(a, site, mask, effect, "direct")
        n = int(mask.sum())
        if any(v.counts["intervene"] != n for v in (result, direct)):
            raise ArithmeticError("intervention on a different number of rows")
        scores = g.f.j.head(result.hidden, t)
        exact = g.f.j.head(direct.hidden, t)
        out[name] = {
            "selected": n,
            "unselected": g.diff(result.hidden[~mask], base.hidden[~mask]),
            "stored": max(
                g.cache_error(v.stored, base.stored) for v in (result, direct)
            ),
            "exact": g.diff(result.hidden, direct.hidden),
            "score": g.diff(scores, exact),
            "bits": int(((scores >= 0.5) ^ (exact >= 0.5)).sum()),
            "rates": {
                key: {
                    "normal": changes(w, result.hidden, scores, base.hidden, plain),
                    "oracle": changes(w, result.hidden, scores, oracle.hidden, target),
                }
                for key, w in mass.items()
            },
        }
    return out


@torch.no_grad()
def audit(model):
    seed = model["seed"]
    probs = learn(seed)
    ids, need, cues = panel(80)
    x = g.f.j.features(ids)
    routes = masks(probs, need, cues)
    mass = {key: weights(need, cues, r) for key, r in RATES.items()}
    a = g.prepare(seed, n=len(ids))
    base = g.run(a, 4, routes["never"], None)
    sites = {}
    for site in g.SITES:
        key = f"site{site}"
        t = torch.tensor(model["weights"][key], dtype=DT)
        if t.shape != (40,) or not torch.isfinite(t).all():
            raise ValueError("weights")
        sites[key] = evaluate(a, site, t, x, routes, base, mass)
    return {
        "seed": seed,
        "rows": len(ids),
        "posterior": {k: v.tolist() for k, v in probs.items()},
        "routing": {
            name: {key: routing(w, m, need) for key, w in mass.items()}
            for name, m in routes.items()
        },
        "sites": sites,
    }


def study(path):
    models = json.loads(Path(path).read_text())
    if tuple(v["seed"] for v in models) != SEEDS:
        raise ValueError("unexpected training run")
    return [audit(v) for v in models]


if __name__ == "__main__":
    g.f.u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
