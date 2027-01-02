"""TRANSIT. Check a closed policy against an adaptive 21-node tree."""

import json
from fractions import Fraction

import rtm_repair_memodaydory_carina as a
import rtm_repair_memodaydory_sundial as su
import torch
from rtm_repair_memodaydory_carina import f, g, require

Q = ("0", "1/16", "2/25", "1/8", "1/2", "7/8", "1")
KINDS = ("F", "joint", "Z")


def gains(t):
    diff = torch.stack((-t, t), 1)
    return torch.stack(((9 * diff - 1) / 128, (18 * diff - 9) / 512), 1)


def center(y):
    return y - y.mean(-1, keepdim=True) + gains(y.new_zeros(1))


def choose(y, q, kind):
    """0 = default, 1 = follow Z, 2 = complement, 3 = query Z but answer F=0 on a tie."""
    if not 0 <= q <= 1:
        raise ValueError("q")
    if kind == "Z" or (kind == "joint" and q == 1):
        return torch.ones(len(y), dtype=torch.long)
    if kind not in KINDS:
        raise ValueError("request")
    v = (1 - q) * y[:, int(kind == "joint")] + (q * 23 / 256 if kind == "F" else 0)
    if kind == "joint":
        return (f._best(torch.cat([v, torch.zeros_like(v[:, :1])], 1)) + 1) % 3
    code = f._best(torch.cat((torch.zeros_like(v[:, :1]), v), 1))
    return torch.where(
        (code != 0) & ((y[:, 0, 0] - y[:, 0, 1]).abs() <= 1e-12), 3, code
    )


def expect(code, t, q, kind):
    """Integrate held-out tool outcomes; no decision uses t at scoring."""
    z = code != 0
    u = 0.5 + torch.where(code == 1, -t, t) * 9 / 128
    u = torch.where(code == 3, 0.5, u)
    ones = torch.ones_like(t)
    if kind == "Z":
        h = j = ones * 155 / 256
        c = ones
    elif kind == "F":
        h = j = torch.where(z, (1 - q) * u + q * 155 / 256, 0.5)
        c = z.double() * (1 + q)
    elif kind == "joint":
        h = (1 - q) * torch.where(z, (u + 155 / 256) / 2, 0.5) + q * 155 / 256
        j = (1 - q) * torch.where(z, (u + 155 / 256 - 0.5) / 2, 25 / 64) + q * 127 / 256
        c = ones * (1 + q)
    else:
        raise ValueError("request")
    return torch.stack((h, j, c, (h + j) / 2 - c / 128), 1)


def trace(code, probes, permit, kind):
    """Select the first channel before consulting permissions."""
    first = (code != 0).long() if kind == "F" else 1 + (code == 0).long()
    second = torch.zeros_like(first)
    active = first.nonzero().flatten()
    observed = torch.zeros_like(first)
    observed[active] = probes[active, 0, first[active] - 1]
    if kind == "Z":
        return torch.stack((observed, first, second), 1)
    more = active[permit[active]]
    second[more] = 3 - first[more]
    extra = probes[more, 1, second[more] - 1]
    pred = (observed ^ (code == 2)) * ((code == 1) | (code == 2))
    pred[more] = observed[more] ^ extra
    if kind == "joint":
        z = observed.clone()
        z[more] = torch.where(first[more] == 1, observed[more], extra)
        pred = 2 * pred + z
    return torch.stack((pred, first, second), 1)


def tree(t, q, kind):
    normal, flipped = a.parts(t)
    law = f._forecast(normal, kind) + f._forecast(flipped, kind, True)
    mass = law.sum(-1)
    gain = (mass[:, :, None] + 3 * law - law.flip(-1)) / 4 if kind == "joint" else law
    answers = f._best(gain / mass[:, :, None])
    value = f._select(gain, answers)
    actions = torch.zeros(len(t), 5, dtype=torch.long)
    for lo, hi, end in ((1, 5, 21), (0, 1, 5)):
        p = mass[:, lo:hi, None]
        steps = value[:, hi:end].reshape(len(t), hi - lo, 2, 2).sum(-1) - f.COST * p
        choices = torch.cat([value[:, lo:hi, None], steps], 2)
        decision = f._best(choices / p)
        actions[:, lo:hi] = decision
        best = f._select(choices, decision)
        value[:, lo:hi] = (1 - q) * value[:, lo:hi] + q * best if lo else best
    denied = actions.clone()
    denied[:, 1:] = 0
    return [f.Policy(answers, steps) for steps in (denied, actions)]


def verify(t, q, kind):
    code = choose(gains(t), q, kind)
    short = expect(code, t, q, kind)
    denied, allowed = tree(t, q, kind)
    long = (1 - q) * a.expect(denied, t, kind) + q * a.expect(allowed, t, kind)
    diff = (long - short).abs().amax(0)
    require(diff.max().item() < 1e-11, f"tree mismatch {q} {kind} {diff}")
    if kind == "F":
        expected = 0.5 + (18 * (1 - q) * t.abs() + 25 * q - 2).clamp_min(0) / 256
        torch.testing.assert_close(short[:, 3], expected, atol=1e-12, rtol=0)
    ix = torch.arange(len(t)).repeat_interleave(4)
    probes = torch.tensor([[[i, i], [j, j]] for i in (0, 1) for j in (0, 1)]).repeat(
        len(t), 1, 1
    )
    for possible, policy in ((False, denied), (True, allowed)):
        if (possible and q == 0) or (not possible and q == 1):
            continue
        actual = trace(
            code[ix], probes, torch.full_like(ix, possible, dtype=torch.bool), kind
        )
        expected = f.apply(policy, ix, probes)
        require(
            torch.equal(actual, expected),
            f"path mismatch {q} {kind} {int((actual != expected).any(1).sum())}",
        )
    return short, diff


def study():
    masses = torch.tensor(
        list(su.posteriors(8, [b["masses"] for b in su.past_bins()])), dtype=g.DT
    )
    masses /= masses.sum()
    w = masses.sum(1)
    t = (masses[:, 2] - masses[:, 0]) / w
    all_t = torch.cat(
        (
            t,
            torch.linspace(-1, 1, 257, dtype=g.DT),
            t.new_tensor([-1 / 9, 1 / 9, -0.5, 0.5]),
        )
    )
    rows = []
    for key in (*Q, "1/4", "3/4", "15/16"):
        q = float(Fraction(key))
        for kind in KINDS:
            v, diff = verify(all_t, q, kind)
            base = choose(gains(torch.zeros_like(t)), q, kind)
            value = w @ v[: len(w)]
            zero = w @ expect(base, t, q, kind)
            rows.append(
                {
                    "kind": kind,
                    "q": key,
                    "full": value.tolist(),
                    "zero": zero.tolist(),
                    "max_error": diff.tolist(),
                    "advantage": float(value[-1] - zero[-1]),
                }
            )
    return {
        "rows": rows,
        "histograms": len(w),
        "total_points": len(all_t),
        "fields": ["H", "J", "checks", "net"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
