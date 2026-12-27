"""RAZOR. Compile the decisions, not a conjecture about the learned wiring.

A response table describes actions conditional on a reply, never the reply
itself. Coding is between evaluations only. A packed slot is not an operand.
Each active slot needs a mask bit plus one side bit if it cannot be packed.
"""

import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_krill as k
import torch

n, o = k.n, k.o
FORMATS = {"half": torch.float16, "bfloat": torch.bfloat16}
ROLES = ("net", "history", "trial", "prefix")
SIGNS = (-1, 1)
PAIRS = torch.tensor(list(product(SIGNS, repeat=2)))


def audit(masters):
    plan = [{name: s + i for i, name in enumerate(ROLES)} for s in masters]
    seeds = [s for row in plan for s in row.values()]
    if len(seeds) != len(set(seeds)) or not all(2005001 <= s < 2006000 for s in seeds):
        raise ValueError("seed collision or range")
    return plan


def world(g, size, wire):
    s, t, d = wire
    A, B, Z, Y = (n.signs(size, g) for _ in range(4))
    noise = torch.randint(32, (size, 4), generator=g)
    x = s * A * torch.where(noise[:, 0] < 25, 1, -1)
    w = t * B * x * torch.where(noise[:, 1] < 29, 1, -1)
    return torch.stack((x, w), 1), n.World(A, B, Z, Y, d, noise[:, 2:])


def query(env, a):
    return n.emit(a, env.A, env.Z, env.noise[:, 0], 27)


def learn(seed, wire):
    g = n.rng(seed)
    r, env = world(g, 2048, wire)
    a, b = n.signs(len(r), g), n.signs(len(r), g)
    return n.estimate(n.Log(r, a, query(env, a), b, env.finish(a, b) * env.Y))


class Policy(NamedTuple):
    first: torch.Tensor
    ids: torch.Tensor
    outputs: torch.Tensor
    counts: tuple
    bits: int


def compile_policy(q):
    a = n.first(q, PAIRS)
    pair = torch.stack([n.second(q, PAIRS, a, torch.full_like(a, z)) for z in SIGNS], 1)
    ids = torch.zeros_like(a)
    counts = []
    outputs = torch.ones(2, 4, 2, dtype=torch.long)
    for i, sign in enumerate(SIGNS):
        use = a == sign
        distinct, index = torch.unique(
            pair[use], dim=0, sorted=True, return_inverse=True
        )
        counts.append(len(distinct))
        ids[use] = index
        outputs[i, : len(distinct)] = distinct
    return Policy(a, ids, outputs, tuple(counts), (max(counts) - 1).bit_length())


def choose(policy, r):
    idx = n.address(r[:, 1], r[:, 0])
    return policy.first[idx], policy.ids[idx]


def decide(policy, a, code, z):
    idx = (a > 0).long()
    # A flipped bit can make a code unreachable. Count it and fall back to id zero.
    bad = code >= torch.tensor(policy.counts)[idx]
    return policy.outputs[idx, torch.where(bad, 0, code), (z > 0).long()], int(
        bad.sum()
    )


class Storage(NamedTuple):
    words: torch.Tensor
    escape: torch.Tensor
    extra: torch.Tensor


def threshold(dtype):
    return {torch.float16: 0x3C00, torch.bfloat16: 0x3F80}[dtype]


def pack(words, code, bits):
    if not (
        0 <= bits <= 2
        and (code >= 0).all()
        and (code < (1 << bits)).all()
        and torch.isfinite(words).all()
    ):
        raise ValueError("invalid coding domain")
    threshold_one = threshold(words.dtype)
    v = words.view(torch.int16).long() & 65535
    m = v[:, :bits] & 32767
    escape = m > threshold_one
    data = (code[:, None] >> torch.arange(bits)) & 1
    new = m + (threshold_one + 1) * (v[:, :bits] >> 15) + (data << 15)
    v[:, :bits] = torch.where(escape, v[:, :bits], new)
    return Storage(v.to(torch.int16).view(words.dtype), escape, data[escape])


def unpack(storage):
    words, escape, extra = storage
    bits = escape.size(1)
    v = words.view(torch.int16).long() & 65535
    payload = v[:, :bits] >> 15
    payload[escape] = extra
    code = (payload << torch.arange(bits)).sum(1)
    m = v[:, :bits] & 32767
    width = threshold(words.dtype) + 1
    original = (m % width) + ((m // width) << 15)
    v[:, :bits] = torch.where(escape, v[:, :bits], original)
    return v.to(torch.int16).view(words.dtype), code


def execute(policy, a, code, ask, finish):
    z = ask(a)
    b, bad = decide(policy, a, code, z)
    return o.Observation(a, z, b, finish(a, b)), bad


def values(caches, h):
    return [v for c in caches for v in c] + list(h)


def revised(prefix, words):
    matrix = prefix[0].state.clone()
    matrix[:, 0, :2, 0] = words.to(o.DT)
    return (prefix[0]._replace(state=matrix), *prefix[1:])


def audit_state(stack, first, policy, r, ask, finish, dtype):
    a, code = choose(policy, r)
    words = first[0].state[:, 0, :2, 0].to(dtype).contiguous()
    stored = pack(words, code, policy.bits)
    z = ask(a)
    restored, read = unpack(stored)
    b, bad = decide(policy, a, read, z)
    obs = o.Observation(a, z, b, finish(a, b))
    token = o.token(a, z)
    left = values(*k.update(stack, revised(first, restored), token))
    right = values(*k.update(stack, revised(first, words), token))
    mismatch = sum(
        int(
            (x.contiguous().view(torch.int64) != y.contiguous().view(torch.int64)).sum()
        )
        for x, y in zip(left, right, strict=True)
    )
    if not torch.isfinite(stored.words).all():
        raise ArithmeticError("nonfinite payload")
    return obs, {
        "mask_bits": stored.escape.numel(),
        "spill_bits": stored.extra.numel(),
        "code_errors": int((read != code).sum()),
        "invalid": bad,
        "word_errors": int(
            (words.view(torch.int16) != restored.view(torch.int16)).sum()
        ),
        "cache_hidden_errors": mismatch,
        "cache_hidden_total": sum(x.numel() for x in left),
        "words": words.numel(),
    }


def grade(paths, env):
    ref = paths["sparse"]
    baseline = ref.y == env.Y
    out = {}
    for name, p in paths.items():
        correct = p.y == env.Y
        f = p.a == env.A
        s = p.b == env.second_key(p.a)
        out[name] = {
            "first": int(f.sum()),
            "second": int(s.sum()),
            "both": int((f & s).sum()),
            "answer": int(correct.sum()),
            "diff": int(
                torch.stack([v != w for v, w in zip(ref, p, strict=True)]).any(0).sum()
            ),
            "fixed": int((baseline & ~correct).sum()),
            "lost": int((~baseline & correct).sum()),
        }
    return out


@torch.no_grad()
def run(plan, wire):
    q, cell, effects = learn(plan["history"], wire)
    policy = compile_policy(q)
    r, env = world(n.rng(plan["trial"]), 512, wire)
    stack = o.t.make(plan["net"])
    prefix = o.setup(stack, n.inputs(plan["prefix"], 24, r))
    first, _ = k.update(stack, prefix, o.decision_token(len(r)))

    def ask(a):
        return query(env, a)

    paths = {
        key: n.direct(table, r, ask, env.finish)
        for key, table in (("sparse", q), ("cell", cell))
    }
    a, code = choose(policy, r)
    paths["external"], bad = execute(policy, a, code, ask, env.finish)
    if bad:
        raise ArithmeticError("invalid reachable code")
    paths["flipped"], invalid = execute(
        policy, a, code ^ int(policy.bits > 0), ask, env.finish
    )
    checks = {}
    for key, dtype in FORMATS.items():
        paths[key], checks[key] = audit_state(
            stack, first, policy, r, ask, env.finish, dtype
        )
    return {
        "wire": wire,
        "seeds": plan,
        "effects": effects,
        "classes": policy.counts,
        "bits": policy.bits,
        "external_bits": len(r) * policy.bits,
        "flipped_invalid": invalid,
        "metrics": grade(paths, env),
        "checks": checks,
    }


def summary(rows):
    def collect(key):
        return {
            k: {m: sum(r[key][k][m] for r in rows) for m in v}
            for k, v in rows[0][key].items()
        }

    checks = collect("checks")
    metrics = collect("metrics")
    return {
        "n": 512 * len(rows),
        "metrics": metrics,
        "checks": checks,
        "external_bits": sum(r["external_bits"] for r in rows),
        "flipped_invalid": sum(r["flipped_invalid"] for r in rows),
        "policies_by_bits": [sum(r["bits"] == i for r in rows) for i in range(3)],
        "matches": all(metrics[k]["diff"] == 0 for k in (*FORMATS, "external")),
        "restored": all(
            v[k] == 0
            for v in checks.values()
            for k in ("code_errors", "invalid", "word_errors", "cache_hidden_errors")
        ),
    }


if __name__ == "__main__":
    plans = audit([2005001 + 100 * j for j in range(8)])
    o.t.setup()
    rows = [run(p, w) for p, w in zip(plans, n.WIRES, strict=True)]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summary(rows),
                "note": "Conditional bits given first action. Unused codes fall back to id zero. Masks and spill bits are logical sizes, not tensor sizes. Only two slots cast at one boundary; no packed word enters model arithmetic.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
