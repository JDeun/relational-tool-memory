"""PINRAIL. Project out the training-row span explained by direct features."""

from types import SimpleNamespace
from typing import NamedTuple

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_read as r
import rtm_repair_memodaydory_gunport as gun
import rtm_repair_memodaydory_gunport_read as rd
import torch

SEEDS = range(1522101, 1522109)
CONTROLS = ("richBase", "withoutPrefix", "randomPrefix")


class Head(NamedTuple):
    projection: torch.Tensor
    base: torch.Tensor
    joined: torch.Tensor
    mapped: torch.Tensor
    matrix: torch.Tensor
    residual: torch.Tensor
    separate: torch.Tensor
    folded: torch.Tensor


def design(x, blank, rich):
    if not rich:
        return r.bias(x)
    outer = (x.unsqueeze(-1) * x.unsqueeze(-2)).flatten(-2)
    return r.bias(r.join(x, outer, blank))


def fit(d, h, y):
    """Estimate the map using training features only, allowing exact collinearity."""
    if d.ndim != 2 or h.ndim != 2 or y.ndim != 1 or not len(d) == len(h) == len(y):
        raise ValueError("Unaligned training rows")
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    keep = s > s[0] * 1e-11
    inverse = (vh[keep].T / s[keep]) @ u[:, keep].T
    a = inverse @ h
    # Iterative refinement stays within the same singular subspace.
    a += inverse @ (h - d @ a)
    proj = d @ a
    residual = h - proj
    base = cw.b.ridge(d, y)
    joined = cw.b.ridge(r.join(d, h), y)
    mapped = cw.b.ridge(r.join(d, proj), y)
    penalty = torch.linalg.inv(torch.eye(d.size(1), dtype=d.dtype) + a @ a.T)
    matrix = torch.linalg.solve(d.T @ d + 0.1 * penalty, d.T @ y)
    combined = cw.b.ridge(r.join(d, residual), y)
    separate = cw.b.ridge(residual, y)
    m = len(base)
    folded = r.join(combined[:m] - a @ combined[m:], combined[m:])
    stats = {
        "rank": int(keep.sum()),
        "cross": float((d.T @ residual).abs().max()) / len(d),
        "baseError": float((combined[:m] - base).abs().max()),
        "splitError": float((combined[m:] - separate).abs().max()),
        "residualFraction": float(
            residual.square().sum() / h.square().sum().clamp_min(1e-30)
        ),
    }
    if not max(stats[tag] for tag in ("cross", "baseError", "splitError")) <= 1e-9:
        raise ArithmeticError("Non-orthogonal residual or altered direct coefficient")
    return Head(a, base, joined, mapped, matrix, combined, separate, folded), stats


def heads(batches, y):
    w = rd.heads(batches, y)
    fitted, stats = {}, {}
    h = torch.cat([b.pair.hp for b in batches]).flatten(0, 1)
    for name in ("simple", "rich"):
        d = torch.cat(
            [design(b.pair.xp, b.blank, name == "rich") for b in batches]
        ).flatten(0, 1)
        fitted[name], stats[name] = fit(d, h, y.flatten())
    return (w, fitted), stats


def score(d, h, w):
    return r.join(d, h - d @ w.projection) @ w.residual


def controls(d, h, w):
    projected = d @ w.projection
    z = score(d, h, w)
    out = {
        "Base": d @ w.base,
        "Joined": r.join(d, h) @ w.joined,
        "Mapped": r.join(d, projected) @ w.mapped,
        "Residual": z,
    }
    err = max(
        cw.c.equal_scores(z, r.join(d, h) @ w.folded),
        cw.c.equal_scores(z, out["Base"] + (h - projected) @ w.separate),
        cw.c.equal_scores(out["Mapped"], d @ w.matrix),
    )
    return out, err


def last(net, empty, x):
    return r.cache.finish(net, empty.state, x.flatten(0, 1)).reshape_as(x)


def read(net, empty, q, w):
    d = design(q.xp, last(net, empty, q.xp), True)
    return score(d, q.hp, w)


def predict(net, v, batch, empty, random, probs, estimate, weights):
    standard, fitted = weights
    q, pred, err = rd.predict(net, v, batch, probs, estimate, standard)
    for tag in ("internal", "noWrite", "removed", "reversed"):
        pred["old_" + tag] = pred.pop(tag)
    rec, gap = rd.recurrent(net, v, q)
    err = max(err, gap)
    for name, w in fitted.items():
        d = design(q.xp, batch.blank, name == "rich")
        readings, delta = controls(d, rec.hp, w)
        pred.update({name + k: z for k, z in readings.items()})
        err = max(err, delta)
    w = fitted["rich"]
    pred["internal"] = pred.pop("richResidual")
    pred["triangle"] = read(net, empty, q, w)
    err = max(err, cw.c.equal_scores(pred["internal"], pred["triangle"]))
    rich = design(q.xp, batch.blank, True)
    pred["withoutPrefix"] = score(rich, batch.blank, w)
    pred["randomPrefix"] = score(rich, last(net, random, q.xp), w)
    for name, x, h in (
        ("reversed", q.xm, rec.hm),
        ("noWrite", batch.token, batch.clean),
        ("removed", torch.zeros_like(q.xp), torch.zeros_like(q.hp)),
    ):
        pred[name] = score(design(x, last(net, empty, x), True), h, w)
    if not all(
        z.shape == q.table.shape[:2] and z.isfinite().all() for z in pred.values()
    ):
        raise ArithmeticError("Bad scores")
    return q, pred, err


def run(net, v, empty, random, estimate, weights):
    e = cw.evidence(v)
    prefix = r.prepare(net, v)
    probs = r.transport(estimate)
    start, end = (
        predict(
            net,
            v,
            rd.inputs(net, v, prefix, empty, probs.joint, cw.infer(h)[v.tools]),
            empty,
            random,
            probs,
            estimate,
            weights,
        )
        for h in (e.original, e.measured)
    )
    updates = rd.replay(
        net,
        v,
        prefix,
        e,
        probs,
        lambda q: read(net, empty, q, weights[1]["rich"]),
        start,
        end,
    )
    return probs, e, start, end, updates


def trial(seed):
    net, train, valid, empty, held = gun.setup(seed)
    weights, stats = heads(*train)
    x = next(iter(valid.values())).x
    noise = torch.randn(
        x.shape,
        generator=torch.Generator().manual_seed(seed * 1000 + 665),
        dtype=x.dtype,
    )
    random = r.prepare(net, SimpleNamespace(x=0.16 * noise))
    records = {
        p: run(net, v, empty, random, held[p], weights) for p, v in valid.items()
    }
    return valid, records, stats


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return gun.evaluate(SEEDS, trial, CONTROLS)


if __name__ == "__main__":
    print(cw.ss.display(report()))
