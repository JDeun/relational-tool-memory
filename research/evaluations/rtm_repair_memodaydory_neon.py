"""NEON. Exercise learned, answer-aware selective reads on two fixed tape pairs."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_granite as g
import rtm_repair_memodaydory_tin as t
import torch

SEEDS = (1702101, 1702102, 1702103)
TAPES = (((0, 0, 0), (1, 1, 0)), ((1, 0, 1), (0, 1, 0)))
PRICE = Q(1, 1024)


def follow(tree, tape):
    r, f = 0, 0
    while tree not in (0, 1):
        action, left, right = tree
        if action == "R":
            answer = tape[0][r]
            r += 1
        elif action == "F":
            answer = tape[1][f]
            f += 1
        else:
            raise ValueError("invalid request")
        tree = right if answer else left
    return tree, r, f


def cases(model):
    errors = [Q(v, 1024) for v in model["rates"]]
    law = t.Law(errors[:3], errors[3], errors[4])
    for i, h, b, quality in product(range(80), range(2), range(2), t.H):
        gain = Q((1 - 2 * b) * (model["m"][i][h] - 32), 32)
        _, policies = law.plan(gain, quality, PRICE)
        for tree in policies:
            yield i, h, b, tree


def selected_read(a, site, mask, x, theta, kind):
    called = torch.zeros_like(mask, dtype=torch.long)

    def effect(idx):
        called.index_add_(0, idx, torch.ones_like(idx))
        return g.f.effects(x[idx], theta)

    result = g.run(a, site, mask, effect, kind)
    if not torch.equal(called, mask.long()) or result.counts["intervene"] != int(
        mask.sum()
    ):
        raise ArithmeticError("unexpected read indices")
    return result, int(called[~mask].sum())


def decide(base, horizon, mask, scores):
    """Only selected rows receive a two-horizon prediction."""
    result = base.clone()
    values = scores.gather(1, horizon[mask, None]).squeeze(1)
    result[mask] = (values >= 0.5).to(base.dtype)
    return result


def compare(a, site, x, theta, horizon, base, mask, plain, full):
    actual, off = selected_read(a, site, mask, x, theta, "matrix")
    direct, d_off = selected_read(a, site, mask, x, theta, "direct")
    answers = []
    scores = []
    for result in (actual, direct, full):
        score = g.f.j.head(result.hidden[mask], theta)
        scores.append(score)
        answers.append(decide(base, horizon, mask, score))
    errors = {
        "plain": max(
            g.diff(y.hidden[~mask], plain.hidden[~mask])["max_abs"]
            for y in (actual, direct)
        ),
        "stored": max(
            g.cache_error(y.stored, plain.stored) for y in (actual, direct, full)
        ),
        "full": g.diff(actual.hidden[mask], full.hidden[mask])["max_abs"],
        "direct": g.diff(actual.hidden, direct.hidden)["max_abs"],
        "scores": max(g.diff(y, scores[0])["max_abs"] for y in scores[1:]),
    }
    bits = {
        "full": int((answers[0] != answers[2]).sum()),
        "direct": int((answers[0] != answers[1]).sum()),
        "plain": int((answers[0][~mask] != base[~mask]).sum()),
    }
    if max(errors.values()) > g.s.TOL or any(bits.values()):
        raise ArithmeticError("selective read mismatch")
    return {
        "site": site,
        "max_errors": errors,
        "bits": bits,
        "unselected_calls": off + d_off,
        "agree": int((answers[0][mask] == base[mask]).sum()),
        "changed": int((answers[0] != base).sum()),
        "matrix": actual.counts,
        "direct": direct.counts,
    }


@torch.no_grad()
def audit(model):
    rows = list(cases(model))
    ids, horizon, base, trees = zip(*rows, strict=True)
    ids, horizon, base = map(torch.tensor, (ids, horizon, base))
    n = len(ids)
    if n != 80 * 2 * 2 * 2 * 8:
        raise ArithmeticError("incomplete panel")
    a = g.prepare(model["seed"], n)
    x = g.f.j.features(ids)
    plain = g.run(a, 4, ids < 0, None)
    panels = []
    masks = []
    for index, tape in enumerate(TAPES):
        chosen, r, f = zip(*(follow(tree, tape) for tree in trees), strict=True)
        masks.append(torch.tensor(chosen, dtype=torch.bool))
        panels.append(
            {
                "tape": index,
                "R": sum(r),
                "F": sum(f),
                "selected": sum(chosen),
                "sites": [],
            }
        )
    for site in g.SITES:
        theta = torch.tensor(model["weights"][f"site{site}"], dtype=g.f.u.DT)
        if theta.shape != (40,) or not bool(theta.isfinite().all()):
            raise ValueError("invalid weights")
        full, _ = selected_read(a, site, ids >= 0, x, theta, "matrix")
        for panel, mask in zip(panels, masks, strict=True):
            panel["sites"].append(
                compare(a, site, x, theta, horizon, base, mask, plain, full)
            )
    return {"seed": model["seed"], "rows": n, "tol": g.s.TOL, "tapes": panels}


if __name__ == "__main__":
    g.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(model["seed"] for model in models) != SEEDS:
        raise ValueError("training seeds")
    print(
        json.dumps([audit(model) for model in models], sort_keys=True, allow_nan=False)
    )
