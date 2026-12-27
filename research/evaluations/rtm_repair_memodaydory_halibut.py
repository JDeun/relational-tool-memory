"""HALIBUT. Use three native 16-bit words strictly between ordinary reads.

Each matrix is split into 21 untouched FP64 values and the three actual
FP16/BF16 values. The latter hold FLUKE codes or remain intact on fallback.
There is no backup of these values in the predictor. The comparison path
which omits decoding deliberately feeds the carrier into native arithmetic.
"""

import json
from copy import deepcopy
from typing import NamedTuple

import rtm_repair_memodaydory_flounder as f
import rtm_repair_memodaydory_fluke as k
import torch

o, s, y = f.o, f.s, f.y
MASTERS = tuple(2203001 + 100 * j for j in range(8))
COEFF = (16, 5, 6, 2)
INDEX = (0, 3, 5, 6)
FORMATS = {"fp16": torch.float16, "bf16": torch.bfloat16}
LAYOUTS = {dtype: k.FORMATS[name] for name, dtype in FORMATS.items()}
# Heads 0,1,2, key coordinate 0, value column 0 on [4,3,2].
SLOTS = (0, 6, 12)
REST = tuple(i for i in range(24) if i not in SLOTS)


def audit(masters):
    rows = [
        {k: v + i for i, k in enumerate(("network", "history", "test", "prefix"))}
        for v in masters
    ]
    flat = [v for row in rows for v in row.values()]
    if len(flat) != len(set(flat)) or not all(2203001 <= v <= 2203999 for v in flat):
        raise ValueError("seed collision or out of range")
    return rows


def integers(x):
    if x.dtype not in FORMATS.values():
        raise TypeError("expected 16-bit storage")
    return x.contiguous().view(torch.int16).int() & 65535


def words(u, dtype):
    if dtype not in FORMATS.values() or not ((u >= 0) & (u < 65536)).all():
        raise ValueError("invalid word or format")
    return u.to(torch.int16).view(dtype)


def bitmap(mask):
    padded = torch.cat((mask, mask.new_zeros((-len(mask)) % 8)))
    return (padded.long().reshape(-1, 8) << torch.arange(8)).sum(1).byte()


def active(marker, n):
    return ((marker[:, None].long() >> torch.arange(8)) & 1).flatten()[:n].bool()


class Carrier(NamedTuple):
    cells: torch.Tensor
    marker: torch.Tensor
    exceptions: torch.Tensor


def encode(cells, signs, fmt):
    """Tensor form of FLUKE with a whole-row exception for out-of-bound cells."""
    if fmt != LAYOUTS.get(cells.dtype):
        raise ValueError("format and storage disagree")
    u = integers(cells)
    if u.shape != signs.shape or u.size(1) != 3 or not (signs.abs() == 1).all():
        raise ValueError("three signs per row required")
    magnitude = u & k.MASK
    ok = (magnitude <= fmt.unit).all(1)
    bit = (signs > 0).int()
    v = u.clone()
    v[ok] = bit[ok] * k.SIGN + (u[ok] >> 15) * (fmt.unit + 1) + magnitude[ok]
    extra = (bit[~ok] << torch.arange(3)).sum(1).byte()
    return Carrier(words(v, cells.dtype), bitmap(ok), extra)


def decode(carry, fmt):
    if fmt != LAYOUTS.get(carry.cells.dtype):
        raise ValueError("format and storage disagree")
    u = integers(carry.cells)
    ok = active(carry.marker, len(u))
    sign, mag = (
        torch.div(u[ok] & k.MASK, fmt.unit + 1, rounding_mode="floor"),
        (u[ok] & k.MASK) % (fmt.unit + 1),
    )
    if (sign > 1).any():
        raise ValueError("unassigned code")
    u[ok] = sign * k.SIGN + mag
    return words(u, carry.cells.dtype)


def read(carry, head=None):
    """Read c first and physically drop the exception c bit before asking."""
    n = len(carry.cells)
    ok = active(carry.marker, n)
    idx = torch.where(ok)[0]
    out = torch.empty(n, dtype=torch.long)
    if head is None:
        out[idx] = integers(carry.cells[idx, 0]).long() >> 15
        out[~ok] = (carry.exceptions & 1).long()
        carry.exceptions.bitwise_right_shift_(1)
    else:
        out[idx] = integers(carry.cells[idx, 1 + head[idx]]).long() >> 15
        out[~ok] = (carry.exceptions.long() >> head[~ok]) & 1
    return 2 * out - 1


class Gap(NamedTuple):
    tail: torch.Tensor
    rest: torch.Tensor
    carry: Carrier
    upper: tuple


def split(caches, reports, mode):
    lo, *upper = caches
    state = lo.state.flatten(1)
    cells = state[:, SLOTS].to(FORMATS[mode])
    carry = encode(cells, reports[:, [2, 0, 1]], k.FORMATS[mode])
    return Gap(lo.tail, state[:, REST], carry, tuple(upper))


def join(gap, cells):
    state = gap.rest.new_empty((len(cells), 24))
    state[:, REST] = gap.rest
    state[:, SLOTS] = cells.to(o.DT)
    return (o.g.cache.Cache(gap.tail, state.reshape(-1, 4, 3, 2)), *gap.upper)


def act(stack, rule, gap, env, fmt, restore):
    a = read(gap.carry) * rule.first
    z = env.ask(a)
    route = o.token(a, z) - 12
    b = read(gap.carry, rule.source[route]) * rule.polarity[route]
    obs = o.Observation(a, z, b, env.finish(a, b))
    cells = decode(gap.carry, fmt) if restore else gap.carry.cells
    later = f.consume(stack, join(gap, cells), a, z)
    return obs, cells, later


def baseline(lower, dtype):
    state = lower.cache.state.clone()
    state[:, :3, 0, 0] = state[:, :3, 0, 0].to(dtype).to(o.DT)
    return lower._replace(cache=lower.cache._replace(state=state))


def accounting(gap, restore):
    carry = gap.carry
    n = len(carry.cells)
    outside = carry.exceptions.numel()
    packed = n - outside
    return {
        "packed": packed,
        "fallback": outside,
        "marker_bits": n,
        "marker_bytes": carry.marker.numel(),
        "marker_reads": (3 if restore else 2) * n,
        "fallback_bits_at_write": 3 * outside,
        "fallback_bits_between": 2 * outside,
        "fallback_bytes": outside,
        "side_bytes": carry.marker.numel() + outside,
        "embedded_signs_between": 3 * packed,
        "side_signs_between": 2 * outside,
        "extra_sign_reads": 2 * n,
        "word_encodes": 3 * packed,
        "word_decodes": 3 * packed if restore else 0,
        "ordinary_split_values": gap.rest.numel(),
        "ordinary_rejoined_values": gap.rest.numel(),
    }


def trial(stack, rule, upper, x, lower, r, env, mode):
    dtype = FORMATS[mode]
    n = len(r)
    valid = torch.ones(n, dtype=torch.bool)
    rounded = baseline(lower, dtype)
    clean = s.advance(stack, upper, x, rounded, None, False)
    direct = s.direct(rule, r, deepcopy(env))
    reference = f.consume(stack, clean.next.caches, direct.a, direct.z)
    original = clean.next.caches[0].state[:, :3, 0, 0].to(dtype)
    paths = {}
    for name in ("restore", "skip"):
        first = s.advance(stack, upper, x, rounded, None, False)
        gap = split(first.next.caches, r, mode)
        obs, cells, later = act(
            stack, rule, gap, deepcopy(env), k.FORMATS[mode], name == "restore"
        )
        # Independent clean processing of the same actual (a,z) also covers
        # any action mismatch without giving the policy a second observation.
        same = f.consume(stack, clean.next.caches, obs.a, obs.z)
        agreement = (
            (obs.a == direct.a)
            & (obs.z == direct.z)
            & (obs.b == direct.b)
            & (obs.y == direct.y)
        )
        paths[name] = {
            "metrics": s.grade(obs, direct),
            "counts": accounting(gap, name == "restore"),
            "packed_unchanged": f.comparison(
                [(gap.carry.cells, original)], active(gap.carry.marker, n)
            )["bits"],
            "first": f.comparison(
                f.hidden(first, clean) + f.caches(first, clean), valid
            ),
            "words": f.comparison([(cells, original)], valid),
            "second": f.comparison(f.hidden(later, same), valid),
            "cache": f.comparison(f.caches(later, same), valid),
            "joint": f.comparison(f.hidden(later, same) + f.caches(later, same), valid),
            "end_to_end": f.comparison(
                f.hidden(first, clean)
                + f.caches(first, clean)
                + [(cells, original)]
                + f.hidden(later, reference)
                + f.caches(later, reference),
                agreement,
            ),
        }
    return {"external": s.grade(direct, direct), "paths": paths}


@torch.no_grad()
def evaluate(stack, rule, r, env, seed):
    prefix = 24 + torch.randint(
        4, (len(r),), generator=torch.Generator().manual_seed(seed)
    )
    lo, *upper = o.setup(stack, o.Inputs(prefix, None))
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(len(r))]
    lower = o.project(stack.nets[0], lo, x)
    return {
        "events": len(r),
        "external_bits": 2 * len(r),
        "external_bytes": len(r),
        "results": {
            mode: trial(stack, rule, upper, x, lower, r, env, mode) for mode in FORMATS
        },
    }


def run(seeds, wire):
    stack = o.t.make(seeds["network"])
    rule = s.estimate(y.history(seeds["history"], 4096, wire, COEFF))
    r, env = y.draw(seeds["test"], 512, wire, COEFF)
    result = evaluate(stack, rule, r, env, seeds["prefix"])
    row = {
        "seeds": seeds,
        "wire": wire,
        "rule": [rule.first, rule.source.tolist(), rule.polarity.tolist()],
        "external": result["results"]["fp16"]["external"],
        "modes": {
            name: {
                "metrics": entry["paths"]["restore"]["metrics"],
                "fallback": entry["paths"]["restore"]["counts"]["fallback"],
                "bits": {k: v["end_to_end"]["bits"] for k, v in entry["paths"].items()},
            }
            for name, entry in result["results"].items()
        },
    }
    return row, result


if __name__ == "__main__":
    table = audit(MASTERS)
    o.t.setup()
    groups = y.families()
    rows, summary = {}, {}
    for j, group in enumerate(("dev", "test")):
        batch = [run(table[4 * j + i], groups[group][k]) for i, k in enumerate(INDEX)]
        rows[group] = [item[0] for item in batch]
        summary[group] = f.merge([item[1] for item in batch])
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summary,
                "tol": f.TOL,
                "accounting": {
                    "seed_count": sum(map(len, table)),
                    "fee32": s.FEE,
                    "coordinates": "Heads 0,1,2 at key coordinate 0, value column 0 carry c,x,w. Each path issues two selected checks. No raw reports reach the second decision.",
                    "storage": "One bit per row in a packed marker and one byte per exception, initially three bits and then two after c is consumed. Embedded c remains in the matrix until restoration. Other 21 cells are split and rejoined. Side bytes exclude temporary tensors and audit copies. External x,w use one byte per row. No peak memory or speed claim.",
                    "checks": "First is before packing. Second and cache compare with the same actual paid token. End to end requires all actions, rewards, original words, hidden states and caches. Overflow rows remain in every denominator. No sign is learned by changing the ordinary computation.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
