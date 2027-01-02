"""Per-observation and conditional writes, with an actual second query."""

import rtm_repair_memodaydory_ladder_bridge as bridge
import torch
import torch.nn.functional as F


def _indices():
    which = torch.arange(24)
    context = which // 4
    options = which % 2
    # Omit the entire paired input, across settings and languages.
    cols = torch.arange(5).expand(24, 5)
    keep = cols + (cols >= context[:, None]).long()
    own = 4 * keep + (which % 4)[:, None]
    return context, options, own


def _unit(x):
    return F.normalize(x, dim=-1, eps=1e-12)


def evidence(history, bank, prior):
    if (
        history.ndim != 3
        or history.shape[:2] != (2, 24)
        or history.dtype != torch.float32
        or not torch.isfinite(history).all()
    ):
        raise ValueError("Invalid history")
    if (
        bank.shape != (2, 2, history.shape[-1])
        or bank.dtype != torch.float32
        or not torch.isfinite(bank).all()
    ):
        raise ValueError("Invalid trained directions")
    c, k, idx = _indices()
    kind = prior["change"][c]
    signed = prior["signed"][c, k].float()
    tau = prior["tau"][c].float()
    if not torch.equal(
        prior["signed"][:, 0] != prior["signed"][:, 1], prior["change"].bool()
    ):
        raise ValueError("Inconsistent effect")
    if not (
        ((tau >= 0) & (tau <= 1)).all()
        and (signed.abs() == 1).all()
        and ((kind == 0) | (kind == 1)).all()
    ):
        raise ValueError("Invalid outcome or trust")
    h5, h12 = _unit(history)
    pair = (h12[idx] + (1 - 2 * kind[:, :, None]).float() * h12[idx ^ 1]) / 2
    out = []
    for j, (keys, tag) in enumerate(((h5[idx], "individual"), (pair, "relation"))):
        mass = prior[tag][c].float()
        if not (mass > 0).all() or not torch.isfinite(mass).all():
            raise ValueError("Expected positive relevance")
        center = keys.mean(dim=1)
        delta = keys - center[:, None, :]
        out.append(
            {
                "keys": _unit(delta),
                "center": center,
                "value": (delta + bank[j, kind]) * signed[:, :, None],
                "signed": signed,
                "trust": tau,
                "mass": mass,
            }
        )
    return out


def retrieve(x, memory, alternate=None):
    look = x if alternate is None else alternate
    query = _unit(_unit(look) - memory["center"])
    score = (memory["keys"] * query[:, None, :]).sum(dim=-1)
    a = score.exp() * memory["mass"]
    a = a / a.sum(dim=1, keepdim=True)
    scale = memory["trust"] * x.norm(dim=-1)
    step = (a[:, :, None] * memory["value"]).sum(dim=1) * scale[:, None]
    return step, a, (a * memory["signed"]).sum(dim=1)


@torch.no_grad()
def route(net, x, history, weights, prior, *, first=1, second=1, fixed=None):
    if (
        first not in (-1, 0, 1)
        or second not in (-1, 0, 1)
        or x.shape != history.shape[1:]
    ):
        raise ValueError("Invalid branch")
    a, b = evidence(history, weights["direction"], prior)
    d1, p1, v1 = retrieve(x, a)
    u = x + first * d1
    after = net.endpoint(u, 6)
    h = bridge.apply(
        after, {k: weights[k] for k in ("center", "residual", "left", "right", "scale")}
    )
    d2, p2, v2 = retrieve(h, b, fixed)
    z = h + second * d2
    y = net.endpoint(z, 13)
    return {
        "write5": u,
        "after6": after,
        "bridge": h,
        "write12": z,
        "after13": y,
        "d1": d1,
        "d2": d2,
        "p1": p1,
        "p2": p2,
        "v1": v1,
        "v2": v2,
    }
