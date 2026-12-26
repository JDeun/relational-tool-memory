"""DECKREAD. No prefix, prediction or observation processing shared across requests."""

import rtm_repair_memodaydory_cranse_cache as cache
import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_grommet_law as law
import rtm_repair_memodaydory_hatchway as hw
import rtm_repair_memodaydory_jackstay as j
import rtm_repair_memodaydory_sternpost as sp
import rtm_repair_memodaydory_trysail as ts
import torch

INTERNAL = ("dense", "idle", "bound")
MODES = (*INTERNAL, "direct", "trained", "mixed")
SCOPES = ("tail", "request", "cycle")


def transport(soft, joint):
    """Stable feasible root of (1-k)t² + (1-p-q+k(p+q))t - kpq = 0."""
    p, q = soft.sigmoid().unbind(1)
    a, b, c, d = joint.unbind(1)
    k = a * d / (b * c)
    delta = 1 - p - q
    u = delta + k * (p + q)
    disc = (
        delta.square()
        + 2 * k * (p * (1 - p) + q * (1 - q))
        + k.square() * (p - q).square()
    )
    root = disc.sqrt()
    # u < 0 implies k < 1. Mask the unused denominators at k=1 and underflow.
    t = torch.where(
        u >= 0,
        2 * k * p * q / torch.where(u >= 0, u + root, 1.0),
        (root - u) / torch.where(u < 0, 2 * (1 - k), 1.0),
    )
    return torch.stack((delta + t, q - t, p - t, t), 1).clamp_min(0)


def locate(data, c, paths):
    x = data["x"][:, : law.g.TOKENS].contiguous()
    held = law.g._read(x, c["theta"].expand(len(x), -1), paths)
    weight = law.posterior(data["history"])[data["tools"]]
    joint = law.mix(c["table"].expand(len(x), -1, -1, -1), held.hard_logits, weight)
    return transport(held.logits, joint)


def orientation(ref):
    return (ref[..., 0] ^ ref[..., 1]).sum(-1) > ref.shape[-2] // 2


def observe(events, inverted):
    # Rectangular balanced design only. The simulator guarantees strict majorities.
    bits = (events[..., 0] ^ events[..., 1] ^ inverted[..., None, None]).sum(
        -1
    ) > events.shape[-2] // 2
    if bits.size(-1) == 3:
        a, b, c = bits.unbind(-1)
        fourth = a ^ ~((b ^ a) & (c ^ a))
        bits = torch.cat((bits, fourth.unsqueeze(-1)), dim=-1)
    return 2 * bits.double() - 1


class Prefix:
    """Compact cache used only between the first and amended reads of one batch."""

    def __init__(self, net, x):
        self.net = net
        self.x = x
        self.state = None
        self.index = None
        self.size = 0

    def dense(self, z):
        if self.state is None:
            self.state = cache.prepare(self.net, self.x[:, :-1])
            self.size = len(self.x)
        m = z.size(1)
        state = (
            self.state
            if m == 1
            else cache.Cache(*(b.repeat_interleave(m, 0) for b in self.state))
        )
        return cache.finish(self.net, state, z.flatten(0, 1)).reshape_as(z)

    def sparse(self, i, z):
        if self.index is None:
            self.index = torch.full((len(self.x),), -1, dtype=torch.long)
        # Only one prefix per input, including when both modes need it.
        ids = torch.unique_consecutive(i)
        ids = ids[self.index[ids] < 0]
        if len(ids):
            more = cache.prepare(self.net, self.x[ids, :-1])
            self.index[ids] = torch.arange(self.size, self.size + len(ids))
            self.size += len(ids)
            if self.state is None:
                self.state = more
            else:
                self.state = cache.Cache(
                    *(torch.cat((a, b)) for a, b in zip(self.state, more, strict=True))
                )
        idx = self.index[i]
        return cache.finish(self.net, cache.Cache(*(b[idx] for b in self.state)), z)

    def retained(self):
        return (self.index.nbytes if self.index is not None else 0) + sum(
            x.nbytes for x in self.state or ()
        )


def predict(mode, prefix, mass, table, c, audit):
    active = None
    if mode == "trained" or mode == "mixed":
        w = c["mlpDirect"]
        z = sp.slot(cw.memory(mass, table), w)
        out = sp.value(z, torch.tanh(z), w)
        if mode == "mixed":
            s = j.direct(mass, table)
            out = ts.mix(s, out, c["mlpDirectAlpha"][ts.group(s, table)])
    else:
        s = j.direct(mass, table)
        if mode == "direct":
            out = s
        else:
            w = c["internal"]
            a = c["internalAlpha"][ts.group(s, table)]
            if mode == "dense":
                z = sp.slot(cw.memory(mass, table), w)
                out = ts.mix(s, sp.value(z, prefix.dense(z) - z, w), a)
            else:
                if mode == "bound":
                    z = sp.slot(cw.memory(mass, table), w)
                    out, _, skip = hw.masks(s, z, a, w, c["bound"])
                elif mode == "idle":
                    out = s.clone()
                    skip = a == 0
                else:
                    raise ValueError(mode)
                active = ~skip
                i, k = active.nonzero(as_tuple=True)
                if len(i):
                    slots = (
                        z[i, k]
                        if mode == "bound"
                        else sp.slot(cw.memory(mass, table)[i, k], w)
                    )
                    h = prefix.sparse(i, slots)
                    out[i, k] = ts.mix(s[i, k], sp.value(slots, h - slots, w), a[i, k])
    if audit is not None:
        if active is None:
            active = torch.ones_like(out, dtype=torch.bool)
        audit.append(
            {
                "mass": mass,
                "table": table,
                "out": out,
                "exact": active,
                "prefixes": prefix.size if prefix else 0,
                "slots": int(active.sum()) if prefix else 0,
                "cache": prefix.retained() if prefix else 0,
            }
        )
    return out > 0


def answer(net, c, paths, data, mode, scope, audit=None):
    if scope == "tail":
        mass, table = data["mass"], data["table"]
    else:
        mass = locate(data, c, paths)
        flip = orientation(data["refs"])
        events = data["events"]
        table = observe(events[:, :, :3] if scope == "cycle" else events, flip)
    prefix = Prefix(net, data["x"]) if mode in INTERNAL else None
    tools = data["tools"]
    old = predict(mode, prefix, mass, table[tools], c, audit)
    if scope != "cycle":
        return old.unsqueeze(0)
    # Reveal 11 only now. One mode changes for each tool in this design.
    new = table.clone()
    new[:, :, 3:] = observe(events[:, :, 3:], flip)
    changed = (new[:, :, 3] != table[:, :, 3]).long().argmax(1)[tools]
    picked = new[tools, changed].unsqueeze(1)
    updated = predict(mode, prefix, mass, picked, c, audit)
    final = old.scatter(1, changed[:, None], updated)
    if audit is not None:
        if not ((new[:, :, 3] != table[:, :, 3]).sum(1) == 1).all():
            raise ArithmeticError("Expected one revision per tool")
        audit[0]["carry"] = (
            sum(t.nbytes for t in (mass, flip, table, old)) + audit[0]["cache"]
        )
        audit[1]["carry"] = sum(t.nbytes for t in (table, new, old, final))
        audit[1]["changed"] = changed
    # Version rollback/reapply use stored answers and relation versions only.
    return torch.stack((old, final, old, final))
