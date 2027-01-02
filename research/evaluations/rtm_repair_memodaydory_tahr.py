"""TAHR. Write paired events into a Dory value head before the question arrives."""

import json
from itertools import product

import rtm_repair_memodaydory_lion as l
import torch

SEEDS = tuple(range(1813201, 1813205))
PAIRS = tuple(product((-1, 1), repeat=2))
H = ((1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))
TOL = 1e-10


def ids():
    return torch.tensor(
        [
            [*(8 + d for d in digits), 12, 13, 14, 15 + 4 * tool + signal]
            for tool, signal, digits in product(
                range(3), range(4), product(range(4), repeat=4)
            )
        ]
    )


def signs(embeddings):
    """Decode both signs using only the four known event embeddings."""
    truth = embeddings.new_tensor(PAIRS)
    coeffs = [l.m.fit(embeddings, y) for y in truth.T]
    scores = torch.stack([l.m.predict(embeddings, c) for c in coeffs], 1)
    if not bool(torch.isfinite(scores).all()):
        raise ArithmeticError("nonfinite event projection")
    return (scores > 0).to(scores.dtype) * 2 - 1, coeffs


def direct(events):
    """Reference computation with no recurrent state."""
    x0, x1, x2, x3 = events.unbind(1)
    contrast = (
        torch.stack((x0 + x1 - x2 - x3, x0 - x1 + x2 - x3, x0 - x1 - x2 + x3), 1) / 4
    )
    contrast[:, 0] += events.mean(1) / 8
    return contrast


def decode(head):
    """Recover the four pairs from the three saved rows of each column."""
    contrasts = head.clone()
    contrasts[:, 0] = torch.round(head[:, 0] * 2) / 2
    mean = 8 * (head[:, :1] - contrasts[:, :1])
    return head.new_tensor(H).T @ contrasts + mean


def reserve(index, values, decay, beta, key, value):
    """Keep the first value head independent of later queries and other heads."""
    decay[:, 0] = 0
    gains = beta.reshape(*value.shape[:-1])
    gains[:, :, 0] = 0
    if index < 4:
        gains[:, :, 0] = 1 / (index + 1)
        key[:, :, 0] = torch.eye(3, dtype=key.dtype, device=key.device)
        basis = value.new_tensor(H)[:, index].clone()
        basis[0] += 1 / 8
        value[:, :, 0] = basis[None, :, None] * values[:, index, None, :]
    return gains.flatten(1)


def _forward(stack, local, values):
    g = l.g
    net = stack.nets[-1]
    prev = l.m.t.expand(stack.prev[-1], len(local))
    state = prev.state.clone()
    state[:, 0] = 0
    tail = prev.tail
    for j, x in enumerate(local.unbind(1)):
        u, packed, d, b = g.cache._project(net, x)
        history = torch.cat((tail, packed[:, None]), 1)
        v, k, q = g.cache._parts(net, history.transpose(1, 2))
        tail = history[:, 1:].clone()
        beta = reserve(j, values, d, b, k, v)
        state = g.s.advance(state, d, beta, k, v)
        if j == 3:
            saved = state[:, 0].clone()
    return l.emit(net, x, u, q, g.cache.Cache(tail, state)), saved


@torch.no_grad()
def process(stack, ids):
    """Return the layer-four result including the persistent [B,4,3,2] state."""
    if (
        ids.ndim != 2
        or ids.shape[1] != 8
        or not bool(((ids[:, :4] >= 8) & (ids[:, :4] <= 11)).all())
    ):
        raise ValueError("expected four event symbols followed by four further tokens")
    pairs, _ = signs(stack.ctx.net.w["model.embed_tokens.weight"][8:12])
    return _forward(stack, l.events(stack, ids)["local"], pairs[ids[:, :4] - 8])[0]


def error(a, b):
    d = (a - b).abs()
    if not bool(torch.isfinite(d).all()):
        raise ArithmeticError("nonfinite model comparison")
    return float(d.max())


@torch.no_grad()
def audit(stack, tokens):
    truth = torch.tensor(PAIRS, dtype=l.DT)
    pairs, coeffs = signs(stack.ctx.net.w["model.embed_tokens.weight"][8:12])
    indices = tokens[:, :4] - 8
    payload = pairs[indices]
    local = l.events(stack, tokens)["local"]
    result, saved = _forward(stack, local, payload)
    base = l.forward(stack, local)
    head = result.cache.state[:, 0]
    expected = direct(payload)
    actual = head.reshape(12, 256, 3, 2)
    deltas = {
        "direct": error(head, expected),
        "after_events": error(head, saved),
        "question": error(actual, actual[:1]),
        "other_heads": error(result.cache.state[:, 1:], base.cache.state[:, 1:]),
        "tail": error(result.cache.tail, base.cache.tail),
        "query": error(result.query, base.query),
        "gate": error(result.gate, base.gate),
        "decoded": error(decode(head), payload),
    }
    decoded = decode(head) > 0
    return {
        "coefficients": coeffs,
        "symbol_errors": int((pairs != truth).sum()),
        "pair_errors": int((decoded != (truth[indices] > 0)).any(-1).sum()),
        "rounded_pair_errors": int(
            ((decode(head.bfloat16().double()) > 0) != (truth[indices] > 0))
            .any(-1)
            .sum()
        ),
        "max_abs": deltas,
        "within_tolerance": max(deltas.values()) <= TOL,
        "rows": len(tokens),
    }


def evaluate():
    tokens = ids()
    return {
        "tol": TOL,
        "nets": {str(seed): audit(l.m.t.make(seed), tokens) for seed in SEEDS},
    }


if __name__ == "__main__":
    l.m.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
