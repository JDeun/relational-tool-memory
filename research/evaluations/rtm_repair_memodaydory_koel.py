"""KOEL. Repair interpreted evidence until the learned feedback state coalesces."""

import json
import math

import rtm_repair_memodaydory_hornbill as h
import torch

a, b, t, g, DT = h.a, h.b, h.t, h.g, h.DT
EDIT = 5
SEEDS = range(1876101, 1876105)


def repair(stack, rows, words, weight, old, idx, sign, mode="internal"):
    if not 0 <= idx < len(rows) or sign not in (-1, 1):
        raise ValueError("invalid edit")
    scores = old.clone()
    m = b.start(words) if idx == 0 else b.choose(old[:, idx - 1])
    active = torch.ones(len(words), dtype=torch.bool)
    calls = active.long() * 0
    for i in range(idx, len(rows)):
        if not active.any():
            break
        ids = active.nonzero().flatten()
        current = h.Row(*(z[ids] for z in rows[i]))
        value = h.compute(stack.nets[1], current, weight, "input", m[ids], mode)
        if i == idx:
            value = value * sign
        scores[ids, i] = value
        calls[ids] += 1
        m[ids] = b.choose(value)
        active[ids] = m[ids] != b.choose(old[ids, i])
    return scores, calls


def suffix(stack, prev, words):
    outputs = []
    for token in words.T:
        hidden = stack.ctx.net.w["model.embed_tokens.weight"][token]
        new = []
        for net, site, p in zip(stack.nets, a.SITES, prev, strict=True):
            nxt, hidden = a.step(net, site, p, hidden)
            new.append(nxt)
        prev = tuple(new)
        outputs.append(hidden)
    return prev, torch.stack(outputs, 1)


def edit_run(stack, weight, words, continuation):
    tape = h.capture(stack, words)
    mask = torch.ones((len(words), h.T), dtype=DT)
    mask[:, EDIT] = -1

    def replay(rows, mode, edits):
        return h.replay(stack, rows, words, weight, "input", mode, edits)

    current = replay(tape.rows, "internal", mask)
    direct = replay(tape.rows, "direct", mask)
    delivered = current.clone()
    info = []
    saved, hidden = suffix(stack, tape.saved, continuation)
    versions = []
    for direction in (1, -1, 1):
        updated, calls = repair(
            stack, tape.rows, words, weight, current, EDIT, direction
        )
        compact, visits = repair(
            stack, tape.rows, words, weight, direct, EDIT, direction, "direct"
        )
        # Evaluation only. Never use this trajectory to generate a revision.
        full = h.capture(stack, words)
        ref = replay(full.rows, "internal", None if direction == 1 else mask)
        end, h4 = suffix(stack, full.saved, continuation)
        delta = b.choose(updated) != b.choose(ref)
        dif = b.choose(current) != b.choose(updated)
        err = float((updated - ref).abs().max())
        info.append(
            {
                "sign": direction,
                "read_count": int(calls.sum()),
                "direct_count": int(visits.sum()),
                "histogram": calls.bincount(minlength=h.T - EDIT + 1).tolist(),
                "changed": int(dif.sum()),
                "changed_final": int(dif[:, -1].sum()),
                "score_error": err,
                "different": int(delta.sum()),
                "final_different": int(delta[:, -1].sum()),
                "vs_direct": int((b.choose(updated) != b.choose(compact)).sum()),
                "vs_delivered": int((b.choose(updated) != b.choose(delivered)).sum()),
                "ordinary_error": g.cache_error(tape.saved, full.saved),
                "suffix_error": g.cache_error(saved, end),
                "hidden_error": float((hidden - h4).abs().max()),
            }
        )
        current, direct = updated, compact
        versions.append(updated)

    # Logical values of the full layout, excluding allocator and common weights.
    def size(xs):
        return sum(x.numel() * x.element_size() for x in xs) // len(words)

    layout = {
        "cache_bytes": size([v for p in tape.saved for v in p]),
        "per_row_bytes": size(tape.rows[0]),
        "tape_bytes": sum(size(z) for z in tape.rows),
        "saved_scores_bytes": size([delivered]),
        "packed_sign_bytes": math.ceil(h.T / 8),
        "all_suffix": h.T - EDIT,
    }
    return info, layout, delivered, versions


def run(seed):
    stack = t.make(seed)
    theta = 1 if seed % 2 else -1
    weight = h.train(stack, h.draw(seed + 20, theta, 160, 20))["input"]
    test = h.draw(seed + 40, theta, 256, 28)
    extra = torch.randint(
        6, 12, (256, 3), generator=torch.Generator().manual_seed(seed + 60)
    )
    info, layout, old, versions = edit_run(stack, weight, test.words, extra)
    return {
        "seed": seed,
        "trace": info,
        "layout": layout,
        "metrics": b.metrics(
            {
                "write": versions[0],
                "damaged": old,
                "retracted": versions[1],
                "reapplied": versions[2],
            },
            test,
        )["metrics"],
    }


def summary(rows):
    seq = [z["trace"][0] for z in rows]
    traces = [s for z in rows for s in z["trace"]]
    return {
        "maxima": {
            k: max(s[k] for s in traces)
            for k in (
                "score_error",
                "different",
                "final_different",
                "vs_direct",
                "ordinary_error",
                "suffix_error",
                "hidden_error",
            )
        },
        "edits": [
            {
                k: sum(z["trace"][i][k] for z in rows)
                for k in (
                    "changed",
                    "changed_final",
                    "vs_delivered",
                    "read_count",
                    "direct_count",
                )
            }
            for i in range(3)
        ],
        "per_history": rows[0]["layout"],
        "suffix_per_edit": sum(r["layout"]["all_suffix"] * 256 for r in rows),
        "histogram": [sum(v) for v in zip(*(s["histogram"] for s in seq), strict=True)],
        "results": {
            k: {
                j: sum(z["metrics"][k][j] for z in rows)
                for j in ("hits", "fixed", "lost", "last", "all")
            }
            for k in rows[0]["metrics"]
        },
    }


if __name__ == "__main__":
    t.setup()
    rows = [run(s) for s in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": summary(rows)}, sort_keys=True, allow_nan=False
        )
    )
