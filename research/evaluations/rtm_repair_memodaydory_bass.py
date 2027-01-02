"""BASS. Amend a paid report stored in the bits of a rounded native cell.

Only the layer-2 matrix is retained at reduced precision. Packed caches use
int16 storage and are never passed to Dory's floating-point operations.
"""

import json
from functools import cache
from typing import NamedTuple

import rtm_repair_memodaydory_carp as c
import rtm_repair_memodaydory_sole as s
import torch

b, t, g, DT = c.b, c.t, c.g, c.DT
SEEDS = range(1932101, 1932105)
RATES = (61, 43, 21, 3)
TYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
EDIT = ("original", "correct", "withdraw", "reapply")


def sample(seed, n, lo, rates):
    rng = torch.Generator().manual_seed(seed)

    def rand(k, *shape):
        return torch.randint(k, (n, *shape), generator=rng)

    prefix = lo + rand(4)
    ctx = rand(4)
    tokens = 4 + rand(8, 7)
    tokens[:, 0] = 4 + ctx
    tokens[:, 3:] = 12 + rand(2, 1)
    latent = 2 * rand(2).to(DT) - 1
    r = latent * torch.where(rand(64) < rates[ctx], 1, -1)
    data = b.Reports(prefix, tokens, r)
    return data, b.question(data) * latent


@cache
def fmt(dtype):
    if dtype not in TYPES.values():
        raise ValueError("storage must be 16-bit")
    return s.Format(7 if dtype == torch.bfloat16 else 10)


def words(state, dtype):
    """Round before encoding; test exponent fields using integers only."""
    return state.to(dtype).contiguous().view(torch.int16)


def check(x, f):
    if x.dtype != torch.int16 or bool(((x.to(torch.int32) & s.MAG) >= f.inf).any()):
        raise ValueError("invalid or nonfinite word")


def pack(x, bit, live, f, limit):
    """Vector equivalent of SOLE.Format.pack with an explicit admission gate."""
    check(x, f)
    if not 0 <= limit <= f.maximum or bit.dtype != torch.bool:
        raise ValueError("invalid code")
    raw = x.to(torch.int32) & 65535
    mag = raw & s.MAG
    ok = live & (mag <= limit)
    code = (bit.int() << 15) | (mag << 1) | (raw >> 15)
    return torch.where(ok, code, raw).to(torch.int16), ok


def unpack(x, live, f, limit):
    check(x, f)
    raw = x.to(torch.int32) & 65535
    mag = (raw & s.MAG) >> 1
    if bool(((mag > limit) & live).any()):
        raise ValueError("carrier outside codebook")
    old = ((raw & 1) << 15) | mag
    return torch.where(live, old, raw).to(torch.int16), live & ((raw >> 15) != 0)


def toggle(x, live):
    return torch.where(live, x.bitwise_xor(-32768), x)


class Result(NamedTuple):
    normal: b.Trace
    restored: list
    bit_audit: list
    logits: torch.Tensor
    mask: torch.Tensor
    stats: dict


def training(stack, data, reg, dtype):
    """The first question has the same rounded prefix as independent replay."""
    lo, mid, _ = b.prefix(stack, data)
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    for i, token in enumerate(data.tokens[:, :4].T):
        lo, h1 = b.native(stack.nets[0], 0, lo, embed[token])
        stage = b.advance(stack.nets[1], mid, h1)
        if i < 3:
            mid = stage.cache._replace(state=stage.cache.state.to(dtype).to(DT))
    return c.Features(
        data, h1, stage, b.classify(c.design(stack, data) @ reg * data.paid).to(DT)
    )


def query(stack, stage, h1, h3, live, bit, fit, direct):
    net = stack.nets[1]
    if direct:
        return c.folded(net, h1, stage, bit.to(DT) * 2 - 1, fit.write)
    result = h3.clone()
    if live.any():
        middle = g.cache.Cache(stage.cache.tail[live], stage.cache.state[live])
        active = b.Stage(middle, *(v[live] for v in stage[1:]))
        result[live] = c.temporary(
            net, h1[live], active, bit[live].to(DT) * 2 - 1, fit.write
        )
    return result


@torch.no_grad()
def execute(stack, data, reg, fit, dtype, mode="marked", bound=1.0, history="edit"):
    """Edit by polarity reversal only. 'right' and 'wrong' are independent
    from-start replays for grading and are never inputs to 'edit'.
    """
    if mode not in ("marked", "direct", "clean") or history not in (
        "edit",
        "right",
        "wrong",
    ):
        raise ValueError("unknown route")
    f = fmt(dtype)
    limit = int(words(torch.tensor([bound]), dtype)[0])
    n = len(data.tokens)
    live = torch.ones(n, dtype=torch.bool)
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    lo, mid, hi = b.prefix(stack, data)
    stats = {
        "paid": 0 if mode == "clean" else n,
        "read_steps": 0,
        "rounded_matrices": 0,
        "attempts": 0,
        "packed": 0,
        "unpacked": 0,
        "rejected": 0,
        "flips": 0,
        "branches": 0,
        "direct_bits_written": 0,
        "direct_bits_read": 0,
    }
    rows, restored, logits, masks = [], [], [], []
    bit_audit = []
    external = None
    for i, token in enumerate(data.tokens.T):
        bit = None
        if i:
            # A signed int16 carrier exists only in the first cell. The
            # remaining 23 words are the unmodified reduced precision state.
            cache = mid.state
            check(cache, f)
            amend = i >= 4 and history == "edit"
            if mode == "marked":
                carrier = cache[:, 0, 0, 0]
                if amend:
                    carrier = toggle(carrier, live)
                    stats["flips"] += int(live.sum())
                original, bit = unpack(carrier, live, f, limit)
                stats["unpacked"] += int(live.sum())
                cache = cache.clone()
                cache[:, 0, 0, 0] = original
            elif mode == "direct":
                if amend:
                    external = ~external
                    stats["flips"] += n
                bit = external
                stats["direct_bits_read"] += n
            check(cache, f)
            restored.append(cache)
            if mode != "clean":
                bit_audit.append((bit, live))
            mid = mid._replace(state=cache.view(dtype).to(DT))
        x = embed[token]
        lo, h1 = b.native(stack.nets[0], 0, lo, x)
        stage = b.advance(stack.nets[1], mid, h1)
        mid = stage.cache
        h3 = c.post(stack.nets[1], h1, stage, b.raw(stage, mid))
        hi, h4 = b.native(stack.nets[2], 4, hi, h3)
        stats["read_steps"] += n
        rows.append(b.Trace(h3, h4, mid.state, mid.tail, hi.state, hi.tail))
        if i == 0 and mode != "clean":
            bit = (b.augmented(x) @ reg) * data.paid >= 0
            if history != "right":
                bit = ~bit
            if mode == "direct":
                external = bit
                stats["direct_bits_written"] += n
        if i >= 3:
            special = h3
            if mode != "clean":
                special = query(stack, stage, h1, h3, live, bit, fit, mode == "direct")
                stats["branches"] += int(live.sum())
            # The four query tokens have the same question type.
            logits.append(b.logit(fit, special, data))
            masks.append(live)
        if i < 6:
            cache = words(mid.state, dtype)
            check(cache, f)
            stats["rounded_matrices"] += n
            if mode == "marked":
                stats["attempts"] += int(live.sum())
                code, allowed = pack(cache[:, 0, 0, 0], bit, live, f, limit)
                stats["rejected"] += int((live & ~allowed).sum())
                stats["packed"] += int(allowed.sum())
                cache[:, 0, 0, 0] = code
                live = allowed
            mid = mid._replace(state=cache)
    if stats["packed"] != stats["unpacked"]:
        raise ArithmeticError("pending carrier")
    return Result(
        b.Trace(*(torch.stack(v, 1) for v in zip(*rows, strict=True))),
        restored,
        bit_audit,
        torch.stack(logits, 1),
        torch.stack(masks, 1),
        stats,
    )


def compare(route, clean, direct, wrong, right, y, sensor):
    versions = (wrong, right, wrong, right)
    matches = {}
    for i, key in enumerate(EDIT):
        actual = route.logits[:, i]
        accepted = route.mask[:, i]
        same = versions[i]
        ref = same.logits[:, i]
        fast = direct.logits[:, i]
        if not torch.isfinite(actual).all():
            raise ArithmeticError("nonfinite score")
        pred = b.classify(actual)
        hit = (pred == y) & accepted
        base = (b.classify(route.logits[:, 0]) == y) & route.mask[:, 0]
        best = sensor == y
        matches[key] = {
            "hits": int(hit.sum()),
            "rejected": int((~accepted).sum()),
            "fixed": int((hit & ~base).sum()),
            "lost": int((base & ~hit).sum()),
            "sensor_hits": int(best.sum()),
            "vs_sensor_fixed": int((hit & ~best).sum()),
            "vs_sensor_lost": int((~hit & best).sum()),
            "direct_hits": int((b.classify(fast) == y).sum()),
            "direct_diff": int(((pred != b.classify(fast)) & accepted).sum()),
            "replay_diff": int(((pred != b.classify(ref)) & accepted).sum()),
            "mask_diff": int((accepted != same.mask[:, i]).sum()),
            "max_direct": c.peak((actual - fast)[accepted]),
            "max_replay": c.peak((actual - ref)[accepted]),
        }
    word_errors = sum(
        int((x != z).sum()) for x, z in zip(route.restored, clean.restored, strict=True)
    )

    def drift(other):
        return {
            name: c.peak(x - z)
            for name, x, z in zip(
                b.Trace._fields, route.normal, other.normal, strict=True
            )
        }

    return {
        "questions": matches,
        "normal_clean": drift(clean),
        "normal_direct": drift(direct),
        "normal_right": drift(right),
        "normal_wrong": drift(wrong),
        "bit_errors": sum(
            int(((z != ref) & active).sum())
            for (z, active), (ref, _) in zip(
                route.bit_audit, direct.bit_audit, strict=True
            )
        ),
        "word_errors": word_errors,
        "word_count": sum(z.numel() for z in route.restored),
        "stats": route.stats,
        "reference_work": {"right": right.stats, "wrong": wrong.stats},
    }


def trial(stack, reg, train, y, valid, z, test, target, seed, dtype):
    tx = training(stack, train, reg, dtype), y
    vx = training(stack, valid, reg, dtype), z
    fit, selection = c.fit_head(stack.nets[1], tx, vx, "multi", seed)

    def run(mode, limit=1.0, history="edit"):
        return execute(stack, test, reg, fit, dtype, mode, limit, history)

    direct = run("direct")
    clean = run("clean")
    sensor = b.classify(c.design(stack, test) @ reg * test.paid) * b.question(test)
    out = {}
    for key, limit in (("unit", 1.0), ("stress", 1 / 64)):
        route = run("marked", limit)
        wrong = run("marked", limit, "wrong")
        right = run("marked", limit, "right")
        out[key] = compare(route, clean, direct, wrong, right, target, sensor)
    return {
        "selection": selection,
        "direct_work": direct.stats,
        "clean_work": clean.stats,
        **out,
    }


def run(seed):
    stack = t.make(seed)
    rates = torch.tensor(RATES)[
        torch.randperm(4, generator=torch.Generator().manual_seed(seed + 10))
    ]
    train, y = sample(seed + 20, 384, 16, rates)
    valid, z = sample(seed + 30, 128, 20, rates)
    test, target = sample(seed + 50, 256, 24, rates)
    reg = c.calibrate(stack, train, y)
    return {
        "seed": seed,
        "rates_out_of_64": rates.tolist(),
        **{
            name: trial(stack, reg, train, y, valid, z, test, target, seed + 40, dtype)
            for name, dtype in TYPES.items()
        },
    }


def summarize(rows):
    def reduce(parts, maximum=False):
        if isinstance(parts[0], dict):
            return {
                k: reduce(
                    [x[k] for x in parts], maximum or k.startswith(("max_", "normal_"))
                )
                for k in parts[0]
                if k != "selection"
            }
        return max(parts) if maximum else sum(parts)

    return {name: reduce([z[name] for z in rows]) for name in TYPES}


if __name__ == "__main__":
    t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize(rows),
                "tolerance": b.TOL,
                "accounting": {
                    "unique_paid_per_net": {
                        "train": 384,
                        "validation": 128,
                        "test": 256,
                    },
                    "common_layer2_bytes": 48,
                    "marked_mask_bool": 1,
                    "external_sign_bool": 1,
                    "steps_per_test_history": 7,
                    "stored_matrices_per_history": 6,
                    "query_ticks": [3, 4, 5, 6],
                    "note": "Repeated questions and precision controls share the same observed histories. Restarts and controls are separate diagnostic work, not independent paid observations. Arithmetic is FP64.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
