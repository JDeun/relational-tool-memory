"""OATS. Recover the selected recurrent matrix and verify the next token scores."""

import json
from collections import Counter

import rtm_repair_memodaydory_ash as a
import rtm_repair_memodaydory_rye as rye
import torch

# Known BF16 values (-1, 1/2, 1), never used to choose a token.
RELATION = (0xBF80, 0x3F00, 0x3F80)
SEEDS = range(1780201, 1780205)
STEPS = 24


def recover(state, costs):
    """Apply identical BF16 rounding, optionally restoring from a packed frame."""
    rounded = state.to(torch.bfloat16)
    if costs is None:
        return rounded.to(state.dtype)
    decoded = []
    for row in rounded.flatten(1).view(torch.uint16).tolist():
        frame = rye.pack(row, RELATION)
        restored, relation = rye.unpack(frame)
        if restored != tuple(row) or relation != RELATION:
            raise ArithmeticError("state or relation was corrupted")
        decoded.append(restored)
        bits, extra = rye.used_bits(frame), rye.exceptions(frame)
        costs["attempts"] += 1
        costs["compact"] += int(rye.mode(frame) != 0)
        costs["exceptions"] += extra
        costs["with_exceptions"] += int(extra != 0)
        costs["restored_state_words"] += len(restored)
        costs["restored_relation_words"] += len(relation)
        costs["used_bits"] += bits
        costs["frame_words"] += len(frame)
        # Same two sizes if the relation words are kept separately. Also
        # account for variable lengths, excluding external indexing on both.
        costs["direct_frame_words"] += (21 if rye.mode(frame) else 25) + 3
        costs["tight_words"] += (bits + 15) // 16
        costs["direct_tight_words"] += (bits - 48 + 15) // 16 + 3
    saved = torch.tensor(decoded, dtype=torch.uint16).view(torch.bfloat16)
    return saved.reshape_as(state).to(state.dtype)


def step(stack, caches, site, ids, costs=None):
    net = stack.ctx.net
    words = net.w["model.embed_tokens.weight"]
    x, count, updated = words[ids], Counter(), []
    for h, layer, prev in zip(a.t.SITES, stack.nets, caches, strict=True):
        saved, u, r = a.g.project(layer, prev, x, count)
        if h == site:
            saved = saved._replace(state=recover(saved.state, costs))
        x = a.g.emit(layer, h, x, u, r, saved.state, count)
        updated.append(saved)
    return net.norm(x) @ words.T, tuple(updated)


def trace(stack, site, prefixes, packed):
    """Fork all 32 forced inputs and a separate autonomous path at the same prefix."""
    if site not in a.t.SITES or prefixes.ndim != 2 or not prefixes.numel():
        raise ValueError("expected a nonempty batch of prefixes and a valid site")
    costs = {
        key: Counter() if packed else None for key in ("prefix", "forced", "greedy")
    }
    caches = a.initial(stack, len(prefixes))
    for ids in prefixes.T[:-1]:
        _, caches = step(stack, caches, site, ids)
    start, caches = step(stack, caches, site, prefixes[:, -1], costs["prefix"])

    idx = torch.arange(len(prefixes)).repeat_interleave(32)
    ids = torch.arange(32).repeat(len(prefixes))
    forced, _ = step(stack, a.select(caches, idx), site, ids, costs["forced"])

    scores, greedy = start, []
    for _ in range(STEPS):
        scores, caches = step(stack, caches, site, scores.argmax(-1), costs["greedy"])
        greedy.append(scores)
    return {"prefix": start, "forced": forced, "greedy": torch.stack(greedy, 1)}, costs


def compare(clean, packed):
    if clean.shape != packed.shape or not torch.isfinite(clean).all():
        raise ValueError("expected equal shapes and finite scores")
    changes = int((clean.argmax(-1) != packed.argmax(-1)).sum())
    if not torch.equal(clean, packed) or changes:
        raise ArithmeticError("packing changed a logit or token")
    return {
        "decisions": clean.numel() // clean.size(-1),
        "logits": clean.numel(),
        "different_logits": 0,
        "different_tokens": changes,
    }


@torch.no_grad()
def audit(seed):
    stack = a.t.make(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    prefixes = torch.randint(32, (32, 8), generator=rng)
    for site in a.t.SITES:
        clean, _ = trace(stack, site, prefixes, False)
        packed, costs = trace(stack, site, prefixes, True)
        checks = {k: compare(clean[k], packed[k]) for k in clean}
        yield {
            "seed": seed,
            "prefix_seed": seed + 100,
            "site": site,
            "storage": costs,
            "checks": checks,
        }


def evaluate():
    rows = [row for seed in SEEDS for row in audit(seed)]
    totals = {}
    for site in a.t.SITES:
        rolled = Counter()
        for row in rows:
            if row["site"] == site:
                for counts in row["storage"].values():
                    rolled.update(counts)
        totals[site] = rolled
    overall = sum(totals.values(), Counter())
    return {
        "relation_words": RELATION,
        "generated_steps": STEPS,
        "rows": rows,
        "sites": totals,
        "overall": overall,
        "compact_at_least_95pct": 20 * overall["compact"] >= 19 * overall["attempts"],
    }


if __name__ == "__main__":
    a.t.setup()
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
