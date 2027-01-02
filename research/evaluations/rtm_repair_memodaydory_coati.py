"""COATI. Bound the change to all token margins before revisiting a late read."""

import json
import math

import rtm_repair_memodaydory_lemur as l
import rtm_repair_memodaydory_tarsier as t
import torch

g = l.g
EPS = 1e-10


def rms_enclosure(group, rad, eps):
    # On the segment from y to y+d the Jacobian spectral norm is at
    # most the inverse RMS denominator at the smallest possible norm.
    lower = (group.norm(dim=-1) - rad).clamp_min(0)
    return rad / (eps + lower.square() / group.size(-1)).sqrt()


def margins(scores, coeff, rad):
    best = scores.argmax(1)
    gap = scores.gather(1, best[:, None]) - scores
    diff = coeff[best][:, None] - coeff[None]
    width = diff.reshape(*diff.shape[:2], 2, 4).norm(dim=-1)
    loss = (width * rad[:, None]).sum(-1)
    reliable = gap > loss + EPS
    reliable.scatter_(1, best[:, None], True)
    return reliable.all(1)


def bound(stack, f, change):
    """change[b,h] bounds the Euclidean change to a head's two raw values."""
    net = stack.nets[-1]
    prefix = g.cache._MIX
    gate = torch.nn.functional.silu(net.linear(prefix + "z_proj", f.u))
    q = g.s.unit(f.q).repeat_interleave(2, 1)
    raw, _ = g.o.read(f.cache.state, q, None, "clean")
    grouped = (gate * raw.flatten(1)).reshape(len(gate), 2, 4)
    per_head = change * gate.reshape(len(gate), 4, 2).abs().amax(-1)
    rad = per_head.reshape(len(gate), 2, 2).norm(dim=-1)
    width = rms_enclosure(grouped, rad, net.c["rms_norm_eps"])
    embeddings = stack.ctx.net.w["model.embed_tokens.weight"]
    coeff = (embeddings @ net.w[prefix + "out_proj.weight"]) * net.w[
        prefix + "norm.weight"
    ]
    return margins(l.logits(stack, f.hidden), coeff, width)


def selected(frame, mask):
    c = frame.cache
    return frame._replace(
        **{
            k: getattr(frame, k)[mask]
            for k in ("x", "u", "q", "d", "b", "k", "v", "hidden")
        },
        cache=c._replace(state=c.state[mask], tail=c.tail[mask]),
    )


def stats(active, certified, changed):
    return {
        k: int(v.sum())
        for k, v in {
            "eligible": active,
            "certified": active & certified,
            "unsafe": active & certified & changed,
            "revisited": active & ~certified,
            "unchanged_revisited": active & ~certified & ~changed,
            "changed": active & changed,
        }.items()
    }


def track(stack, base, effect, mode):
    early, delta = t.start(stack, base, effect)
    active = torch.ones(len(delta), dtype=torch.bool)
    decisions = []
    for j, h in enumerate(early):
        d = l.logits(stack, h).argmax(1)
        decisions.append(d)
        active &= d == base.choices[:, j]
    rows = []
    norm = delta.norm(dim=(-1, -2))
    decay = torch.ones_like(norm)
    for j, direction in enumerate(t.directions(base), start=4):
        f = base.frames[j]
        decay = decay * f.d.exp()
        if mode == "decay":
            size = g.s.unit(f.q).repeat_interleave(2, 1).norm(dim=-1) / math.sqrt(3)
            change = norm * decay * size
        elif mode == "direction":
            change = norm * direction.norm(dim=-1)
        else:
            raise ValueError("unknown bound")
        cert = bound(stack, f, change)
        read = active & ~cert
        pred = base.choices[:, j].clone()
        if bool(read.any()):
            revised = t.hidden(stack, selected(f, read), delta[read], direction[read])
            pred[read] = l.logits(stack, revised).argmax(1)
        decisions.append(pred)
        rows.append((active.clone(), cert))
        active &= pred == base.choices[:, j]
    return torch.stack(decisions, 1), rows


@torch.no_grad()
def audit(seed):
    stack = l.t.make(seed)
    effect = l.effects(seed, True)
    base = l.drive(stack, 2, l.effects(seed))
    predictions = {
        name: track(stack, base, effect, name) for name in ("decay", "direction")
    }
    full = l.drive(stack, 2, effect)
    changed = full.choices != base.choices
    prefix = torch.cat(
        (torch.ones_like(changed[:, :1]), (~changed[:, :-1]).int().cumprod(1).bool()), 1
    )
    report = {}
    for name, (pred, rows) in predictions.items():
        errors = int(((pred != full.choices) & prefix).sum())
        detail = {}
        for j, (active, cert) in enumerate(rows, start=4):
            if not torch.equal(active, prefix[:, j]):
                raise ArithmeticError("different departure time")
            detail[str(j)] = stats(active, cert, changed[:, j])
        totals = {k: sum(v[k] for v in detail.values()) for k in detail["4"]}
        if errors or totals["unsafe"]:
            raise ArithmeticError("invalid reuse")
        report[name] = {"prefix_errors": errors, "totals": totals, "steps": detail}
    return report


if __name__ == "__main__":
    l.t.setup()
    print(
        json.dumps(
            {"eps": EPS, "nets": {str(s): audit(s) for s in l.SEEDS}},
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
