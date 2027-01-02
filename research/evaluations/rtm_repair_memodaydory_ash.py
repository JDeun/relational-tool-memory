"""ASH. Compare interactive recurrent writes with an exact causal implementation."""

import json
from collections import Counter
from itertools import product

import rtm_repair_memodaydory_titanium as t
import torch
import torch.nn.functional as F

g = t.g
DT = t.DT
SEEDS = (1741101, 1741102, 1741103)
ACTIONS = "UVPK"


def initial(stack, n):
    return tuple(t.expand(c, n) for c in stack.prev)


def select(caches, idx):
    return tuple(c._replace(tail=c.tail[idx], state=c.state[idx]) for c in caches)


def step(stack, caches, site, tokens, write, mode):
    if site not in t.SITES or mode not in ("literal", "direct", "stale"):
        raise ValueError("unrecognized update")
    if write.shape != (len(tokens), 6):
        raise ValueError("expected six query taps")
    x = stack.ctx.net.w["model.embed_tokens.weight"][tokens]
    updated = []
    for h, net, prev in zip(t.SITES, stack.nets, caches, strict=True):
        if h == site and mode != "direct":
            patch = F.pad(write[:, None], (42, 0, 0, 2))
            prev = prev._replace(tail=prev.tail + patch)
        saved, u, q = g.project(net, prev, x, Counter())
        if h == site and mode == "direct":
            taps = net.w[g.cache._MIX + "conv1d.weight"][-6:, 0]
            window = torch.cat((prev.tail[:, :, -6:], saved.tail[:, -1:, -6:]), 1)
            raw = (window.transpose(1, 2) * taps).sum(2) + write * taps[:, 0]
            q = F.silu(raw).reshape(-1, 2, 3)
        x = g.emit(net, h, x, u, q, saved.state, Counter())
        updated.append(saved)
    return x, tuple(updated) if mode != "stale" else caches


def reveal(visible, action, answer):
    if ((action < 1) | (action > 4)).any():
        raise ValueError("choose U,V,P,K")
    idx = (action + 2)[:, None]
    if visible.gather(1, idx).any():
        raise ValueError("repeated action")
    return visible.scatter(1, idx, answer[:, None]), 5 + (action - 1) * 2 + (
        answer > 0
    ).long()


def decisions(logits, visible, depth):
    blocked = torch.cat(
        (torch.zeros_like(visible[:, :1], dtype=torch.bool), visible[:, 3:] != 0), 1
    )
    choice = logits[:, :5].masked_fill(blocked, -torch.inf).argmax(1)
    if depth == 2:
        choice.zero_()
    return choice, logits[:, 5:].argmax(1)


def trace(stack, site, raw, mode, params):
    w, b, read, bias = params
    n = len(raw)
    idx = torch.arange(n)
    visible = F.pad(raw[:, :3], (0, 4))
    caches = initial(stack, n)
    tokens = torch.full((n,), 4)
    trace = torch.zeros(n, 3, 3, dtype=torch.long)
    values = torch.zeros(n, 3, 9, dtype=DT)
    memory = torch.zeros(n, 3, sum(k[0].numel() for c in caches for k in c), dtype=DT)
    for depth in range(3):
        write = (visible @ w + b[depth]).tanh()
        out, caches = step(stack, caches, site, tokens, write, mode)
        logits = out @ read + bias
        action, answer = decisions(logits, visible, depth)
        trace[idx, depth, 0] = action
        trace[idx, depth, 1] = torch.where(action == 0, answer + 1, 0)
        values[idx, depth] = logits
        memory[idx, depth] = torch.cat([v.flatten(1) for c in caches for v in c], 1)
        ask = action != 0
        if not ask.any():
            break
        idx = idx[ask]
        selected = action[ask]
        response = raw[idx, selected + 2]
        trace[idx, depth, 2] = response.long()
        visible, tokens = reveal(visible[ask], selected, response)
        caches = select(caches, ask)
    return trace, values, memory


def params(seed):
    rng = torch.Generator().manual_seed(10 * seed + 1)
    return tuple(
        torch.randn(shape, dtype=DT, generator=rng)
        for shape in ((7, 6), (3, 6), (8, 9), (9,))
    )


def compare(left, right):
    trace, values, memory = left
    other, out, saved = right
    return {
        "different": int((trace != other).flatten(1).any(1).sum()),
        "score_error": float((values - out).abs().max()),
        "state_error": float((memory - saved).abs().max()),
    }


@torch.no_grad()
def audit(seed):
    stack = t.make(seed)
    p = params(seed)
    raw = torch.tensor(list(product((-1, 1), repeat=7)), dtype=DT)
    rows = []
    for site in t.SITES:
        actual = trace(stack, site, raw, "literal", p)
        direct = compare(actual, trace(stack, site, raw, "direct", p))
        stale = compare(actual, trace(stack, site, raw, "stale", p))
        calls = (actual[0][:, :, 0] != 0).sum(1)
        if direct["different"] or max(direct.values()) > 1e-10:
            raise ArithmeticError("inconsistent expansion")
        rows.append(
            {
                "site": site,
                "calls": torch.bincount(calls, minlength=3).tolist(),
                "direct": direct,
                "stale": stale,
            }
        )
    return {"seed": seed, "rows": rows}


if __name__ == "__main__":
    t.setup()
    print(json.dumps([audit(s) for s in SEEDS], sort_keys=True, allow_nan=False))
