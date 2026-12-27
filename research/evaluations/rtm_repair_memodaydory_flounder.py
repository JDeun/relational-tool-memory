"""FLOUNDER. Decode the action from a written column, then invert it.

Each distinct query group used by the three columns gets one FP64 slope and
one packed coordinate. Only this header and ordinary caches cross the gap.
A separate replay control saves the old columns and all required upper state.
"""

import json
from copy import deepcopy
from typing import NamedTuple

import rtm_repair_memodaydory_oyster as y
import rtm_repair_memodaydory_squid as s
import torch

o = s.o
MASTERS = tuple(2201001 + 100 * j for j in range(8))
COEFF = (16, 4, 7, 2)
INDEX = (1, 2, 4, 7)
DTYPES = {"fp64": o.DT, "fp16": torch.float16, "bf16": torch.bfloat16}
TOL = 1e-8


def audit(masters):
    table = [
        {k: v + i for i, k in enumerate(("network", "history", "test", "prefix"))}
        for v in masters
    ]
    flat = [v for row in table for v in row.values()]
    if len(set(flat)) != len(flat) or not all(2201001 <= v <= 2201999 for v in flat):
        raise ValueError("seed collision or out of range")
    return table


class Header(NamedTuple):
    code: torch.Tensor
    ratio: torch.Tensor
    repeat: int  # static network configuration


def header(q, repeat):
    if q.dtype != o.DT or q.size(-1) != 3 or q.size(1) < 3 or repeat <= 0:
        raise ValueError("expected FP64 three-coordinate repeated heads")
    shared = q[:, :3:repeat]
    if not torch.equal(shared.repeat_interleave(repeat, 1)[:, :3], q[:, :3]):
        raise ValueError("mismatched queries")
    j = shared.abs().argmax(-1)
    i = (j + 1) % 3
    qi = shared.gather(2, i[..., None]).squeeze(-1)
    qj = shared.gather(2, j[..., None]).squeeze(-1)
    code = (i << (2 * torch.arange(i.size(1)))).sum(1).byte()
    return Header(code, -qi / qj, repeat)


def indices(h):
    row = torch.arange(len(h.code))[:, None]
    head = torch.arange(3)
    group = head // h.repeat
    i = (h.code.long()[:, None] >> (2 * group)) & 3
    return (row, head, i), (row, head, (i + 2) % 3), h.ratio[:, group]


def encode(p, sign, h, dtype):
    ii, jj, slope = indices(h)
    r = p[ii]
    value = 2 * sign + r / (1 + r.abs())
    out = p.clone()
    out[ii] = value
    out[jj] = p[jj] + slope * (value - r)
    return out.to(dtype).to(o.DT)


def invert(p, h):
    ii, jj, slope = indices(h)
    value = p[ii]
    t = value - 2 * o.b.classify(value)
    ok = (t.abs() < 1) & torch.isfinite(slope)
    r = t / torch.where(ok, 1 - t.abs(), 1)
    restored = p.clone()
    restored[ii] = r
    restored[jj] = p[jj] - slope * (value - r)
    ok &= torch.isfinite(restored).all(-1)
    # Failed columns stay as written. Failure is counted even if numerically close.
    return torch.where(ok[..., None], restored, p), ok


def columns(cache):
    return cache.state[:, :3, :, 0]


def replace(cache, p):
    state = cache.state.clone()
    state[:, :3, :, 0] = p
    return cache._replace(state=state)


def read(cache, h, head):
    i = (h.code.long() >> (2 * (head // h.repeat))) & 3
    return o.b.classify(cache.state[torch.arange(len(i)), head, i, 0])


def consume(stack, caches, a, z):
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.token(a, z)]
    step = o.project(stack.nets[0], caches[0], x)
    return s.advance(stack, caches[1:], x, step, None, False)


def act(stack, rule, caches, h, env, dtype):
    lo, *upper = caches
    a = rule.first * read(lo, h, 0)
    z = env.ask(a)
    route = o.token(a, z) - 12
    b = rule.polarity[route] * read(lo, h, rule.source[route] + 1)
    obs = o.Observation(a, z, b, env.finish(a, b))
    raw, ok = invert(columns(lo), h)
    saved = raw.to(dtype).to(o.DT)
    ok &= torch.isfinite(saved).all(-1)
    saved = torch.where(ok[..., None], saved, columns(lo))
    next_cache = replace(lo, saved)
    later = consume(stack, (next_cache, *upper), a, z)
    return obs, raw, saved, ok, later


class Snapshot(NamedTuple):
    original: torch.Tensor
    upper: tuple
    query: torch.Tensor
    gate: torch.Tensor


def backup(lower, upper, repeat, dtype):
    return Snapshot(
        columns(lower.cache).to(dtype).clone(),
        tuple(o.g.cache.Cache(c.tail.clone(), c.state.clone()) for c in upper),
        lower.q[:, ::repeat].clone(),
        lower.gate.clone(),
    )


def replay(stack, saved, lo, a, z, repeat):
    cache = replace(lo, saved.original.to(o.DT))
    step = o.Terms(
        cache, saved.query.repeat_interleave(repeat, 1), saved.gate, None, None, None
    )
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(len(a))]
    early = s.advance(stack, saved.upper, x, step, None, False)
    return early, consume(stack, early.next.caches, a, z)


def comparison(pairs, valid):
    """Per-event joint equality, treating signed zero as distinct for bits."""
    close = valid.clone()
    match = valid.clone()
    maximum = 0.0
    for left, right in pairs:
        n = len(left)
        x = left.contiguous()
        z = right.contiguous()
        exact = (
            x.view(torch.uint8).reshape(n, -1) == z.view(torch.uint8).reshape(n, -1)
        ).all(1)
        diff = (x.to(o.DT) - z.to(o.DT)).abs().reshape(n, -1).amax(1)
        finite = torch.isfinite(diff)
        match &= exact & finite
        close &= (diff <= TOL) & finite
        maximum = max(maximum, float(torch.where(finite, diff, 0).max()))
    return {"bits": int(match.sum()), "within": int(close.sum()), "maximum": maximum}


def hidden(left, right):
    return [(getattr(left, k), getattr(right, k)) for k in ("logit", "h1", "h3", "h4")]


def caches(left, right):
    return [
        (v, w)
        for a, b in zip(left.next.caches, right.next.caches, strict=True)
        for v, w in zip(a, b, strict=True)
    ]


def cost(h, checkpoint):
    n = len(h.code)

    def size(x):
        return x.numel() * x.element_size() // n

    upper = sum(size(x) for c in checkpoint.upper for x in c)
    qgate = size(checkpoint.query) + size(checkpoint.gate)
    return {
        "groups": h.ratio.size(1),
        "header_bits": h.ratio.size(1) * 66,
        "header_bytes": size(h.code) + size(h.ratio),
        "replay_columns_bytes": size(checkpoint.original),
        "replay_upper_bytes": upper,
        "replay_query_gate_bytes": qgate,
        "replay_bytes": size(checkpoint.original) + upper + qgate,
        "extra_sign_reads": 2,
        "inversions": 3,
    }


def trial(stack, rule, upper, x, lower, r, env, teacher, dtype):
    n = len(r)
    repeat = lower.q.size(1) // stack.nets[0].c["linear_num_key_heads"]
    h = header(lower.q, repeat)
    p = columns(lower.cache).to(dtype).to(o.DT)
    base = lower._replace(cache=replace(lower.cache, p))
    checkpoint = backup(base, upper, repeat, dtype)
    signs = r[:, [2, 0, 1]]
    code = encode(p, signs, h, dtype)
    written = lower._replace(cache=replace(lower.cache, code))
    first = s.advance(stack, upper, x, written, None, False)
    obs, raw, restored, ok, later = act(
        stack, rule, first.next.caches, h, deepcopy(env), dtype
    )
    # Diagnostics only. Neither initial reports nor old columns reach act().
    clean = s.advance(stack, upper, x, base, None, False)
    ref = consume(stack, clean.next.caches, obs.a, obs.z)
    replayed, cold = replay(
        stack, checkpoint, first.next.caches[0], obs.a, obs.z, repeat
    )
    all_rows = torch.ones(n, dtype=torch.bool)
    valid = ok.all(1)
    correct = o.b.classify(code[indices(h)[0]]) == signs
    return {
        "metrics": s.grade(obs, teacher),
        "signs": int(correct.sum()),
        "all_signs": int(correct.all(1).sum()),
        "invalid_columns": int((~ok).sum()),
        "invalid_rows": int((~valid).sum()),
        "inverse_fp64": comparison([(raw, p)], valid),
        "stored": comparison([(restored.to(dtype), p.to(dtype))], valid),
        "first": comparison(hidden(first, clean), all_rows),
        "second": comparison(hidden(later, ref), valid),
        "cache": comparison(caches(later, ref), valid),
        "joint": comparison(hidden(later, ref) + caches(later, ref), valid),
        "end_to_end": comparison(
            [(restored.to(dtype), p.to(dtype))]
            + hidden(first, clean)
            + hidden(later, ref)
            + caches(later, ref),
            valid & correct.all(1) & (obs.a == teacher.a) & (obs.b == teacher.b),
        ),
        "replay": comparison(
            hidden(replayed, clean)
            + caches(replayed, clean)
            + hidden(cold, ref)
            + caches(cold, ref),
            all_rows,
        ),
    }, cost(h, checkpoint)


@torch.no_grad()
def evaluate(stack, rule, r, env, seed):
    prefix = 24 + torch.randint(
        4, (len(r),), generator=torch.Generator().manual_seed(seed)
    )
    lo, *upper = o.setup(stack, o.Inputs(prefix, None))
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(len(r))]
    lower = o.project(stack.nets[0], lo, x)
    direct = s.direct(rule, r, deepcopy(env))
    results, costs = {}, {}
    for mode, dtype in DTYPES.items():
        results[mode], costs[mode] = trial(
            stack, rule, upper, x, lower, r, env, direct, dtype
        )
    return {
        "events": len(r),
        "teacher": s.grade(direct, direct),
        "results": results,
    }, costs


def run(seeds, wire):
    stack = o.t.make(seeds["network"])
    rule = s.estimate(y.history(seeds["history"], 4096, wire, COEFF))
    r, env = y.draw(seeds["test"], 512, wire, COEFF)
    result, costs = evaluate(stack, rule, r, env, seeds["prefix"])
    row = {
        "wire": wire,
        "seeds": seeds,
        "rule": [rule.first, rule.source.tolist(), rule.polarity.tolist()],
        "teacher": result["teacher"],
        "metrics": {k: v["metrics"] for k, v in result["results"].items()},
    }
    return row, result, costs


def merge(rows, key=""):
    if isinstance(rows[0], dict):
        return {k: merge([row[k] for row in rows], k) for k in rows[0]}
    return max(rows) if key == "maximum" else sum(rows)


if __name__ == "__main__":
    table = audit(MASTERS)
    o.t.setup()
    groups = y.families()
    rows, summary = {}, {}
    costs = None
    for j, group in enumerate(("dev", "test")):
        batch = [run(table[4 * j + i], groups[group][k]) for i, k in enumerate(INDEX)]
        if costs is None:
            costs = batch[0][2]
        if any(item[2] != costs for item in batch):
            raise AssertionError("layout varies across networks")
        rows[group] = [item[0] for item in batch]
        summary[group] = merge([item[1] for item in batch])
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summary,
                "tol": TOL,
                "per_event": costs,
                "accounting": {
                    "seed_count": sum(map(len, table)),
                    "fee32": s.FEE,
                    "storage": "Each original, encoded and restored column crosses the named storage boundary. inverse_fp64 is before the last cast. Header coordinate pairs use two bits per query group packed in one byte total. Ratios, other cells and ordinary arithmetic use FP64. Replay also needs the shared decision word and an extra upper computation. Direct carries two logical bits in one byte.",
                    "checks": "bits and within count complete events. Invalid inversions remain failures in all restoration counts. maximum is the largest finite absolute difference. first and second include raw ordinary reads and hidden outputs. cache covers all three post-token matrices and tails. Joint requires both second and cache. end_to_end also requires restored columns, first reads, three signs and both actions. Action metrics favor internal relative to direct.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
