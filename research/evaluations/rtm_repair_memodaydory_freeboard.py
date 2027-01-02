"""FREEBOARD. Exact projection of four possible replies by a weighted threshold."""

import json
from itertools import product

import rtm_repair_memodaydory_gantry as g
import rtm_repair_memodaydory_mooring as m
import torch
from rtm_repair_memodaydory_coaster import require

DEN = 4
LCM = 60
UNIT = 4 * DEN * LCM
BASE = (0, 2, 3)


def grid():
    rows = [x for x in product(range(DEN + 1), repeat=4) if sum(x) == DEN]
    return [torch.tensor([x for x in rows if h == 1 or x[1] == 0]) for h in range(4)]


def contrast(y):
    diag = y.diagonal(dim1=1, dim2=2).sum(1)
    return y.sum(1)[:, BASE] - diag[:, None]


def threshold(c):
    """All slopes are 1/4 except for the movable mass with slope 1/2."""
    b = torch.cat((c, torch.full_like(c[:, :1], -DEN)), 1)
    mult = c.new_tensor([1, 1, 1, 2])
    vals, order = b.sort(1, descending=True)
    weight = mult[order]
    denom = weight.cumsum(1)
    trial = ((vals * weight).cumsum(1) - 4 * DEN) * (LCM // denom)
    level = trial.amax(1)
    x = mult * (b * LCM - level[:, None]).clamp_min(0)
    require(bool((x.sum(1) == UNIT).all()), "Unit mass")
    return x


def expand(x):
    q = x.new_zeros((len(x), 4, 4))
    q[:, :, BASE] = x[:, None, :3]
    q.diagonal(dim1=1, dim2=2).add_(x[:, 3, None])
    return q


def optimal(y, p):
    # Normal-cone inequalities for all four vertices, in exact integer units.
    residual = y * (UNIT // DEN) - p
    score = (residual * p).sum((1, 2))
    fixed = residual.sum(1)[:, BASE]
    moving = residual.diagonal(dim1=1, dim2=2).sum(1, keepdim=True)
    return (torch.cat((fixed, moving), 1) * UNIT <= score[:, None]).all(1)


def act(x, k):
    j = x
    h = UNIT + j - j.flip(-1)
    u = {"H": h, "J": 2 * j, "balanced": h + 2 * j}[k]
    tie = u == u.amax(-1, keepdim=True)
    mask = tie & (h == h.masked_fill(~tie, -1).amax(-1, keepdim=True))
    return j.masked_fill(~mask, -1).argmax(-1), tie.sum(-1) == 1


def radix(x, b):
    value = x[..., 0]
    for i in range(1, x.size(-1)):
        value = value * b + x[..., i]
    return value


def witness():
    y = torch.zeros(2, 4, 4, dtype=torch.long)
    y[0, :, 0] = DEN
    y[1, :, 3] = DEN
    y[1, 1] = y[0, 1]
    p = expand(threshold(contrast(y)))
    a, strict = act(p[:, 1], "balanced")
    require(
        torch.equal(y[0, 1], y[1, 1]) and bool(strict.all()) and a[0] != a[1], "Witness"
    )
    return {
        "observed": 1,
        "inputs": y.tolist(),
        "projected": p[:, 1].tolist(),
        "actions": a.tolist(),
    }


def report():
    rows = grid()
    ids = torch.cartesian_prod(*(torch.arange(len(a)) for a in rows))
    require(len(ids) == 118125, "Grid")
    keys = []
    law = []
    support = torch.zeros(5, dtype=torch.long)
    actions = torch.zeros(2, 4 * (DEN + 1) ** 4, 4, dtype=torch.long)
    err = 0.0
    for ix in ids.split(2048):
        y = torch.stack([a[ix[:, j]] for j, a in enumerate(rows)], 1)
        c = contrast(y)
        x = threshold(c)
        p = expand(x)
        require(bool(optimal(y, p).all()), "KKT")
        ref = g.project(y.double() / DEN)
        err = max(err, float((ref - p.double() / UNIT).abs().max()))
        require(err <= 1e-9, "Floating-point projection")
        for k in m.CRITERIA:
            a, unique = act(p, k)
            require(torch.equal(m._terminal(ref, k)[0], a), "Action")
            if k == "balanced":
                groups = radix(y, DEN + 1) + torch.arange(4) * (DEN + 1) ** 4
                idx = groups * 4 + a
                for j, keep in enumerate((torch.ones_like(unique), unique)):
                    actions[j] += torch.bincount(
                        idx[keep], minlength=actions[j].numel()
                    ).view_as(actions[j])
        for bit in (1, 2):
            dest = torch.arange(4) ^ bit
            eye = torch.eye(4, dtype=x.dtype)
            change = x[:, 3, None, None] * (eye[dest] - eye)
            require(torch.equal(p + change, p[:, dest]), "Amendment")
        keys.append(radix(c + 4 * DEN, 8 * DEN + 1))
        law.append(radix(x, UNIT + 1))
        support += torch.bincount((x > 0).sum(1), minlength=5)
    count = (actions > 0).sum(2)
    ambiguous = count > 1
    return {
        "den": DEN,
        "unit": UNIT,
        "cases": len(ids),
        "edits": 8 * len(ids),
        "contrasts": torch.cat(keys).unique().numel(),
        "states": torch.cat(law).unique().numel(),
        "supportSizes": support.tolist(),
        "optimal": len(ids),
        "maxError": err,
        "groups": int((count[0] > 0).sum()),
        "ambiguous": int(ambiguous[0].sum()),
        "ambiguousStrict": int(ambiguous[1].sum()),
        "tieDependent": int((ambiguous[0] & ~ambiguous[1]).sum()),
        "example": witness(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
