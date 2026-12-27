"""EARWIG. Repair the downstream cache after a persistent hard gate reconverges."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_cricket as c
import torch

m, g, t, DT = c.m, c.g, c.t, c.DT
EDIT = 2
T = 16
SEEDS = range(1894101, 1894105)


class Snapshot(NamedTuple):
    saved: tuple
    h3: torch.Tensor
    m: torch.Tensor


def retain(history):
    # No layer-4 output logits are needed in this correction contract.
    return [Snapshot(x.saved, x.h3, x.m) for x in history]


def slice_state(state, ids):
    return tuple(g.cache.Cache(z.tail[ids], z.state[ids]) for z in state)


def place(dest, src, ids):
    dest.tail[ids] = src.tail
    dest.state[ids] = src.state


def transport(net, old, hidden, delta):
    # Recompute keys from the old shared suffix, without consulting a new answer.
    _, p, d, b = g.cache._project(net, hidden)
    window = torch.cat([old.tail, p[:, None]], 1)
    _, keys, _ = g.cache._parts(net, window.transpose(1, 2))
    x = delta * d.exp()[..., None, None]
    gates = b.reshape(keys.shape[:-1])
    for k, beta in zip(keys.unbind(1), gates.unbind(1), strict=True):
        dot = (x * k[..., None]).sum(-2)
        x = x - k[..., None] * (beta[..., None] * dot).unsqueeze(-2)
    return x


def repair(stack, words, model, old, flip):
    n = len(words)
    closed = torch.full((n,), -1, dtype=torch.long)
    out = old[:EDIT]
    counts = Counter({"full": 0, "drain": 0, "transport": 0})
    for i in range(EDIT, len(old)):
        active = (closed < 0).nonzero().flatten()
        drain = ((closed >= 0) & (i <= closed + 3)).nonzero().flatten()
        carry = ((closed >= 0) & (i > closed + 3)).nonzero().flatten()
        prev = out[-1].saved
        origin = old[i]
        frame = Snapshot(
            tuple(g.cache.Cache(z.tail.clone(), z.state.clone()) for z in origin.saved),
            origin.h3.clone(),
            origin.m.clone(),
        )
        if len(active):
            stamp = c.gate(model, -1 if flip and i == EDIT else 1)
            fresh = m.step(
                stack,
                slice_state(prev, active),
                words[active, i + 2],
                model.u,
                stamp,
                "physical",
            )
            for dest, src in zip(frame.saved, fresh.saved, strict=True):
                place(dest, src, active)
            frame.h3[active] = fresh.h3
            frame.m[active] = fresh.m
            done = fresh.m == origin.m[active]
            closed[active[done]] = i
        if len(drain):
            p = prev[2]
            high = g.project(
                stack.nets[2],
                g.cache.Cache(p.tail[drain], p.state[drain]),
                origin.h3[drain],
                Counter(),
            )[0]
            place(frame.saved[2], high, drain)
        if len(carry):
            p = prev[2]
            before = old[i - 1].saved[2]
            if not torch.allclose(
                p.tail[carry], before.tail[carry], atol=1e-10, rtol=0
            ):
                raise ArithmeticError("downstream history still differs")
            base = g.cache.Cache(before.tail[carry], before.state[carry])
            delta = transport(
                stack.nets[2], base, origin.h3[carry], p.state[carry] - base.state
            )
            frame.saved[2].state[carry] += delta
        counts.update(full=len(active), drain=len(drain), transport=len(carry))
        out.append(frame)
    # If the sign coalesces we could wrongly assume the old high cache is safe.
    stopped = closed >= 0
    diffs = torch.stack(
        [
            torch.maximum(
                m.errors(z.saved[2].tail, q.saved[2].tail),
                m.errors(z.saved[2].state, q.saved[2].state),
            )
            for z, q in zip(out, old, strict=True)
        ],
        1,
    )
    at_stop = diffs[torch.arange(n)[stopped], closed[stopped]]
    counts.update(
        stopped=int(stopped.sum()),
        stale_at_stop=int((at_stop > 1e-8).sum()),
        stale_final=int(((diffs[:, -1] > 1e-8) & stopped).sum()),
        visits=n * (len(old) - EDIT),
    )
    return out, dict(counts)


def forward(stack, state, model, extra):
    outputs = []
    bits = []
    for word in extra.T:
        z = m.step(stack, state, word, model.u, c.gate(model), "physical")
        state = z.saved
        outputs.append(z.h4)
        bits.append(z.m)
    return state, torch.stack(outputs, 1), torch.stack(bits, 1)


def verify(stack, model, record, reference, extra):
    err = max(
        g.cache_error(x.saved, y.saved) for x, y in zip(record, reference, strict=True)
    )
    a, x, bits = forward(stack, record[-1].saved, model, extra)
    b, y, expected = forward(stack, reference[-1].saved, model, extra)
    return {
        "trace_error": err,
        "terminal_error": g.cache_error(record[-1].saved, reference[-1].saved),
        "future_cache_error": g.cache_error(a, b),
        "future_hidden_error": float((x - y).abs().max()),
        "different": int((c.outputs(record) != c.outputs(reference)).sum()),
        "future_different": int((bits != expected).sum()),
    }


def run(seed):
    stack = t.make(seed)
    theta = 1 if seed % 2 else -1
    train = c.sample(seed + 30, theta, 160, 16, T, 29)
    model = c.train(stack, c.training_rows(stack, train), seed + 60)
    data = c.sample(seed + 90, theta, 192, 24, T, 29)
    extra = torch.randint(
        4, 12, (len(data.words), 3), generator=torch.Generator().manual_seed(seed + 220)
    )
    with torch.no_grad():
        delivered = retain(c.trace(stack, data.words, model, edit=EDIT))
        first, cost1 = repair(stack, data.words, model, delivered, False)
        undo, cost2 = repair(stack, data.words, model, first, True)
        redo, cost3 = repair(stack, data.words, model, undo, False)
        clean = retain(c.trace(stack, data.words, model))
        versions = {}
        for label, now, ref, cost in (
            ("correct", first, clean, cost1),
            ("withdraw", undo, delivered, cost2),
            ("reapply", redo, clean, cost3),
        ):
            versions[label] = {
                "cost": cost,
                "check": verify(stack, model, now, ref, extra),
            }
        metrics = c.grade(
            {
                "write": c.outputs(first),
                "damaged": c.outputs(delivered),
                "withdraw": c.outputs(undo),
                "redo": c.outputs(redo),
            },
            data,
        )
        storage = m.storage(delivered[0].saved)["logical_cache_bytes_per_row"]
    return {"seed": seed, "versions": versions, "storage": storage, **metrics}


def summarize(rows):
    versions = {}
    for label in rows[0]["versions"]:
        v = [r["versions"][label] for r in rows]
        versions[label] = {
            "cost": {k: sum(z["cost"][k] for z in v) for k in v[0]["cost"]},
            "check": {k: max(z["check"][k] for z in v) for k in v[0]["check"]},
        }
    stats = {
        name: {
            k: sum(z["metrics"][name][k] for z in rows)
            for k in ("hits", "fixed", "lost", "last", "joint")
        }
        for name in rows[0]["metrics"]
    }
    return {
        "versions": versions,
        "metrics": stats,
        "bytes_per_row_per_token": rows[0]["storage"] + 8 * 9,
    }


if __name__ == "__main__":
    t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": summarize(rows)}, sort_keys=True, allow_nan=False
        )
    )
