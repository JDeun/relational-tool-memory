"""GRAPHITE. A clean cache cannot force identical self-selected continuations."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_granite as g
import torch

SEEDS = (1692101, 1692102, 1692103)


def choose(hidden, vocab):
    scores = hidden @ vocab.T
    if not bool(scores.isfinite().all()):
        raise ArithmeticError("nonfinite token score")
    return scores.argmax(1)


def follow(a, initial, forced=None):
    """Intervene once only, even if a later choice happens to be token 4."""
    vocab = a.ctx.net.w["model.embed_tokens.weight"]
    off = torch.zeros(len(a.word), dtype=torch.bool)
    steps = [initial]
    tokens = []
    for j in range(3):
        current = steps[-1]
        word = choose(current.hidden, vocab) if forced is None else forced[:, j]
        tokens.append(word)
        stack = a._replace(prev=current.stored, word=vocab[word])
        steps.append(g.run(stack, 4, off, None))
    return torch.stack(tokens, 1), steps


def divergence(tokens, reference):
    """Count the first mismatch per row, ignoring subsequent reconvergence."""
    changed = tokens != reference
    first = changed.long().argmax(1)
    seen = changed.any(1)
    return {
        "first": torch.bincount(first[seen], minlength=changed.size(1)).tolist(),
        "never": int((~seen).sum()),
        "different": changed.sum(0).tolist(),
    }


def memory_error(left, right, field):
    return torch.stack(
        [
            g.s.differences(getattr(a, field), getattr(b, field))
            for a, b in zip(left.stored, right.stored, strict=True)
        ]
    ).amax(0)


def compare(left, right):
    ids, steps = left
    ref, baseline = right
    report = divergence(ids, ref)
    rows = []
    for i, (a, b) in enumerate(zip(steps, baseline, strict=True)):
        state = memory_error(a, b, "state")
        tail = memory_error(a, b, "tail")
        hidden = g.s.differences(a.hidden, b.hidden)
        same = (ids[:, :i] == ref[:, :i]).all(1)
        # At i=0 the intended intervention may change only the hidden output.
        change = torch.maximum(state, tail)
        if i:
            change = torch.maximum(change, hidden)
        rows.append(
            {
                "state": g.s.summarize(state),
                "tail": g.s.summarize(tail),
                "hidden": g.s.summarize(hidden),
                "same_prefix": int(same.sum()),
                "unexpected": int((same & (change > g.s.TOL)).sum()),
            }
        )
    return {**report, "steps": rows}


def site_report(a, site, x, t, base):
    selected = torch.ones(len(x), dtype=torch.bool)
    routes = {}
    for kind in ("matrix", "direct"):
        result = g.run(a, site, selected, lambda i: g.f.effects(x[i], t), kind)
        routes[kind] = follow(a, result)
        routes[kind + "_fixed"] = follow(a, result, base[0])
    return {
        "site": site,
        **{name: compare(path, base) for name, path in routes.items()},
        "exact": compare(routes["matrix"], routes["direct"]),
        "exact_fixed": compare(routes["matrix_fixed"], routes["direct_fixed"]),
    }


@torch.no_grad()
def audit(model):
    seed = model["seed"]
    a = g.prepare(seed)
    ids = torch.arange(80)
    base = follow(a, g.run(a, 4, ids < 0, None))
    x = g.f.j.features(ids)
    sites = []
    for h in g.SITES:
        t = torch.tensor(model["weights"][f"site{h}"], dtype=g.f.u.DT)
        if t.shape != (40,) or not bool(t.isfinite().all()):
            raise ValueError("unexpected coefficients")
        sites.append(site_report(a, h, x, t, base))
    return {"seed": seed, "tol": g.s.TOL, "rows": len(ids), "sites": sites}


def study(path):
    models = json.loads(Path(path).read_text())
    if tuple(model["seed"] for model in models) != SEEDS:
        raise ValueError("unexpected training run")
    return [audit(model) for model in models]


if __name__ == "__main__":
    g.f.u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
