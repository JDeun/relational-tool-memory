"""SILVER. Replay a probe correction at a delayed read without changing the stream."""

import json
import sys
from pathlib import Path
from typing import NamedTuple

import rtm_repair_memodaydory_granite as g
import torch

SEEDS = (1692101, 1692102, 1692103)


class Edit(NamedTuple):
    rows: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor


def record(ids):
    """Only observed probe results are editable. Preserve device, history and time."""
    rows = (ids % 5 != 0).nonzero().flatten()
    before = ids[rows]
    after = before + 2 * (before % 5 % 2) - 1
    return Edit(rows, before, after)


def apply(ids, edit, undo=False):
    old, new = (edit.after, edit.before) if undo else (edit.before, edit.after)
    if not torch.equal(ids[edit.rows], old):
        raise ValueError("stale probe correction")
    return ids.index_copy(0, edit.rows, new)


def revisions(ids, edit):
    corrected = apply(ids, edit)
    revoked = apply(corrected, edit, undo=True)
    reapplied = apply(revoked, edit)
    return ids, corrected, revoked, reapplied


def ordinary(a, token):
    word = a.ctx.net.w["model.embed_tokens.weight"][token].expand_as(a.word)
    return g.run(
        a._replace(word=word), 4, torch.zeros(len(word), dtype=torch.bool), None
    )


def delayed(a):
    for token in (5, 6):
        a = a._replace(prev=ordinary(a, token).stored)
    return a


def matrix(a, site, stored, delta):
    """Reconstruct the temporary read via the exact convolution window from the call."""
    k = g.SITES.index(site)
    post = stored[k]
    window = torch.cat((a.prev[k].tail, post.tail[:, -1:]), 1)
    _, _, r = g.cache._parts(a.nets[k], window.transpose(1, 2))
    q = g.s.unit(r).repeat_interleave(post.state.size(1) // r.size(1), 1)
    raw, temp = g.o.read(post.state, q, delta, "persist")
    direct, _ = g.o.read(post.state, q, delta, "direct")
    return temp, g.diff(raw, direct)["max_abs"]


class Trace(NamedTuple):
    matrix: torch.Tensor
    hidden: torch.Tensor
    score: torch.Tensor


def changes(left, right, rows):
    data = {
        k: g.diff(getattr(left, k)[rows], getattr(right, k)[rows])
        for k in Trace._fields
    }
    binary = (left.score[rows] >= 0.5) != (right.score[rows] >= 0.5)
    data["binary"] = {
        "rows": int(binary.any(1).sum()),
        "current": int(binary[:, 0].sum()),
        "next": int(binary[:, 1].sum()),
    }
    return data


def check(a, site, t, ids, clean, follow):
    x = g.f.j.features(ids)
    # All rows have a history. Only the observed probes change between revisions.
    mask = torch.ones_like(ids, dtype=torch.bool)

    def effect(i):
        return g.f.effects(x[i], t)

    literal = g.run(a, site, mask, effect, "matrix")
    direct = g.run(a, site, mask, effect, "direct")
    temp, err = matrix(a, site, literal.stored, effect(torch.arange(len(ids))))
    score = g.f.j.head(literal.hidden, t)
    estimate = g.f.j.head(direct.hidden, t)
    checks = {
        "raw": err,
        "hidden": g.diff(literal.hidden, direct.hidden)["max_abs"],
        "score": g.diff(score, estimate)["max_abs"],
        "binary": int(((score >= 0.5) != (estimate >= 0.5)).sum()),
    }
    later = [
        ordinary(a._replace(prev=result.stored), 5) for result in (literal, direct)
    ]
    checks["stored"] = max(
        g.cache_error(clean.stored, r.stored) for r in (literal, direct)
    )
    checks["follow_hidden"] = max(
        g.diff(follow.hidden, r.hidden)["max_abs"] for r in later
    )
    checks["follow_stored"] = max(g.cache_error(follow.stored, r.stored) for r in later)
    return Trace(temp, literal.hidden, score), checks


def audit(a, site, t):
    ids = torch.arange(len(a.word))
    edit = record(ids)
    clean = ordinary(a, 4)
    follow = ordinary(a._replace(prev=clean.stored), 5)
    paths = [check(a, site, t, state, clean, follow) for state in revisions(ids, edit)]
    original, corrected, undo, redo = [r[0] for r in paths]
    checks = {k: max(c[k] for _, c in paths) for k in paths[0][1]}
    return {
        "site": site,
        "change": changes(corrected, original, edit.rows),
        "unrelated": changes(corrected, original, ids % 5 == 0),
        "undo": changes(undo, original, ids),
        "redo": changes(redo, corrected, ids),
        "max_errors": checks,
    }


@torch.no_grad()
def study(model):
    seed = model["seed"]
    a = delayed(g.prepare(seed))
    sites = []
    for site in g.SITES:
        t = torch.tensor(model["weights"][f"site{site}"], dtype=g.f.u.DT)
        if t.shape != (40,) or not bool(t.isfinite().all()):
            raise ValueError("invalid COBALT parameters")
        sites.append(audit(a, site, t))
    return {
        "seed": seed,
        "tol": g.s.TOL,
        "rows": len(a.word),
        "edited": len(record(torch.arange(len(a.word))).rows),
        "sites": sites,
    }


if __name__ == "__main__":
    g.f.u.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    if tuple(m["seed"] for m in models) != SEEDS:
        raise ValueError("expected COBALT training seeds")
    print(json.dumps([study(m) for m in models], sort_keys=True, allow_nan=False))
