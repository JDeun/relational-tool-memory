"""NIGHTINGALE. Learn a protected direction and follow interference downstream."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_toucan as t
import torch

k = t.k
SEEDS = tuple(range(1863101, 1863105))
STEPS = 13
METHODS = ("basis", "state", "query", "trained")
EMBED = "model.embed_tokens.weight"


def inputs(prefixes, seed):
    return t.e.tokens(prefixes, seed, 6, 12, (*range(12), 15))


def second(values):
    # The mean is deliberately not subtracted.
    x = values.transpose(0, 1)
    return x.transpose(1, 2) @ x / values.shape[0]


def moments(stack, ids):
    net = stack.nets[0]
    embed = stack.ctx.net.w[EMBED]
    cache = k.t.expand(stack.prev[0], len(ids))
    state, query = [], []
    calls = Counter()
    for pos, word in enumerate(ids.T):
        cache, _, q = k.g.project(net, cache, embed[word], calls)
        if pos:
            state.append(cache.state.transpose(-1, -2).reshape(len(ids), 8, 3))
            query.append(k.g.s.unit(q).repeat_interleave(4 // q.size(1), 1))
    return second(torch.cat(state)), second(torch.cat(query))


def minimum(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    direction = vectors[:, :, 0]
    anchor = direction.gather(1, direction.abs().argmax(1, keepdim=True))
    return values[:, 0], torch.where(anchor < 0, -direction, direction)


class Bank(NamedTuple):
    writes: torch.Tensor
    directions: torch.Tensor
    base_energy: torch.Tensor
    state_energy: torch.Tensor
    query_energy: torch.Tensor


def bank(state, query):
    """Order by head, value column, then basis 0:3, state, query."""
    if state.shape != (8, 3, 3) or query.shape != (4, 3, 3):
        raise ValueError("expected eight state columns and four query heads")
    es, ds = minimum(state)
    eq, dq = minimum(query)
    eye = torch.eye(3, dtype=state.dtype).expand(8, 3, 3)
    directions = torch.cat((eye, ds[:, None], dq.repeat_interleave(2, 0)[:, None]), 1)
    columns = (
        torch.eye(8, dtype=state.dtype)[:, None, :, None] * directions[:, :, None, :]
    )
    writes = columns.reshape(40, 4, 2, 3).transpose(-1, -2).contiguous()
    energies = state.diagonal(dim1=-2, dim2=-1)
    return Bank(writes, directions.flatten(0, 1), energies, es, eq.repeat_interleave(2))


def choose(candidates, loss):
    if loss.shape != (40,) or not bool(torch.isfinite(loss).all()):
        raise ValueError("expected forty finite training losses")
    column, row = divmod(int(candidates.base_energy.argmin()), 3)
    return {
        "basis": 5 * column + row,
        "state": 5 * int(candidates.state_energy.argmin()) + 3,
        "query": 5 * int(candidates.query_energy.argmin()) + 4,
        "trained": int(loss.argmin()),
    }


def read(state, directions):
    # Row zero is the clean network. All other rows have separate caches.
    view = state.reshape(len(directions) + 1, -1, 4, 3, 2)
    return (view[1:] * directions[:, None]).sum((2, 3, 4))


def project(state, directions, signs):
    before = read(state, directions)
    delta = t.A * signs.to(state.dtype) - before
    view = state.reshape(len(directions) + 1, -1, 4, 3, 2).clone()
    view[1:] += delta[..., None, None, None] * directions[:, None]
    saved = view.reshape_as(state)
    return saved, delta.square().sum(1)


class Frame(NamedTuple):
    activations: dict
    values: torch.Tensor
    external: torch.Tensor
    writes_sq: torch.Tensor


def run(stack, ids, head, directions, full):
    """Execute independent rows together. The first path stores a separate bit."""
    n = len(ids)
    paths = len(directions) + 1
    embed = stack.ctx.net.w[EMBED]
    layers = (0, 2, 4) if full else (0,)
    prev = [k.t.expand(stack.prev[j], paths * n) for j in range(len(layers))]
    count = Counter()
    for lag, word in enumerate(ids.T, start=-1):
        x = embed[word].repeat(paths, 1)
        if lag == 0:
            external = x[:n] @ head >= 0
            signs = t.sign(x[n:] @ head).reshape(-1, n)
        elif lag > 0:
            signs = t.sign(read(prev[0].state, directions))
        outputs = {}
        for j, h in enumerate(layers):
            net = stack.nets[j]
            cache, u, q = k.g.project(net, prev[j], x, count)
            if h == 0 and lag >= 0:
                updated, writes_sq = project(cache.state, directions, signs)
                cache = cache._replace(state=updated)
                # The transient sign from this update is not a persistent bit.
                del signs
            prev[j] = cache
            x = k.g.emit(net, h, x, u, q, cache.state, count)
            outputs[h] = x.reshape(paths, n, -1)
        if lag >= 0:
            yield Frame(outputs, read(prev[0].state, directions), external, writes_sq)


def train(stack, ids, head, candidates):
    errors = []
    for frame in run(stack, ids, head, candidates.writes, False):
        x = frame.activations[0]
        errors.append((x[1:] - x[:1]).square().sum((1, 2)))
    return torch.stack(errors).sum(0)


def measure(frame, truth):
    pred = torch.cat(((frame.external.long() * 2 - 1)[None], t.sign(frame.values)))
    result = {
        name: t.accuracy(z, truth)
        for name, z in zip(("direct", *METHODS), pred, strict=True)
    }
    for j, row in enumerate(result.values()):
        row["write_sq"] = 0.0 if not j else float(frame.writes_sq[j - 1])
        for h, x in frame.activations.items():
            diff = x[j] - x[0]
            if not bool(torch.isfinite(diff).all()):
                raise ArithmeticError("nonfinite interference")
            row[f"sq_{h}"] = float(diff.square().sum())
            row[f"max_{h}"] = float(diff.abs().max())
    return result


def combine(rows):
    out = {}
    for field in rows[0]:
        operation = max if field.startswith("max_") else sum
        out[field] = operation(row[field] for row in rows)
    return out


def summarize(rows):
    return {name: combine([row[name] for row in rows]) for name in ("direct", *METHODS)}


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    head = t.fit_sign(stack.ctx.net.w[EMBED])
    training = inputs(t.e.g.TRAIN, seed + 500)
    candidates = bank(*moments(stack, training))
    losses = train(stack, training, head, candidates)
    selection = choose(candidates, losses)
    selected = candidates.writes[list(selection.values())]
    # Finish all choices on training data before drawing the new sequences.
    testing = inputs(t.e.g.TEST, seed + 600)
    answer = torch.where(testing[:, 1] == 13, -1, 1)
    steps = [
        measure(frame, answer) for frame in run(stack, testing, head, selected, True)
    ]
    if len(steps) != STEPS:
        raise ArithmeticError("unexpected number of test reads")
    return {
        "seed": seed,
        "selection": selection,
        "directions": {
            name: candidates.directions[j].tolist() for name, j in selection.items()
        },
        "energies": {
            "basis": candidates.base_energy.tolist(),
            "state": candidates.state_energy.tolist(),
            "query": candidates.query_energy.tolist(),
        },
        "training_losses": losses.tolist(),
        "steps": steps,
        "total": summarize(steps),
    }


def comparisons(cases):
    out = {}
    for mode in METHODS[1:]:
        counts = Counter()
        for row in cases:
            a, b = row["total"][mode], row["total"]["basis"]
            sign = tuple(
                "lower" if a[key] < b[key] else "higher" if a[key] > b[key] else "equal"
                for key in ("sq_0", "sq_4")
            )
            counts["_".join(sign)] += 1
        out[mode] = dict(counts)
    return out


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "candidate_order": ["basis0", "basis1", "basis2", "state", "query"],
        "column_order": "head times two plus value index",
        "cases": cases,
        "summary": summarize([row["total"] for row in cases]),
        "steps": [summarize([row["steps"][i] for row in cases]) for i in range(STEPS)],
        "vs_basis_0_then_4": comparisons(cases),
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
