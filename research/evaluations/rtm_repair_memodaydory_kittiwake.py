"""KITTIWAKE. Route probes to a learned key at the actual read time."""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_auk as u
import torch

g = u.g
t = u.t
DT = u.DT
SITES = u.SITES
SEEDS = (1836101, 1836102, 1836103)
N = 192
TOL = 1e-10
CONFLICT = slice(1, 3)


def probes(rng, n):
    """Clean source reports can be noisy. Corruption in transit is separate."""
    channel = torch.randint(2, (n,), generator=rng)
    a = torch.randint(2, (n, 8), generator=rng).to(DT) * 2 - 1
    b = a.clone()
    b[:, 3:] *= -1
    pairs = torch.stack((a, b), -1)
    preferred = pairs[torch.arange(n), :, channel]
    flipped = torch.randint(4, (n, 8), generator=rng) == 0
    return pairs, torch.where(flipped, -preferred, preferred), u.SIGNS.T[channel]


def weights(pairs, delivered):
    """The inference path does not see the channel, original or edit location."""
    conflict = pairs[..., 0] != pairs[..., 1]
    d = (conflict * pairs[..., 0] * delivered).sum(-1)
    odds = 3.0**d
    p = odds / (1 + odds)
    return torch.stack((p, 1 - p), -1)


def key_fit(q):
    # Only the two public token encodings of A are used as targets.
    y = u.SIGNS[CONFLICT, 0]
    return torch.linalg.solve(q.T @ q + 1e-4 * torch.eye(q.size(-1), dtype=DT), q.T @ y)


def temporary(state, key, w):
    # The two values retain the separate channel probabilities.
    edit = math.sqrt(key.numel()) * key[:, None] * w[:, None, :]
    view = state.clone()
    view[:, 0] += edit
    return view


def reduced(query, key, w):
    correction = torch.zeros((len(w), 4, 2), dtype=DT)
    correction[:, 0] = (g.s.unit(query)[:, 0] @ key)[:, None] * w
    return correction


class Trace(NamedTuple):
    hidden: torch.Tensor
    queries: dict
    states: tuple
    written: torch.Tensor | None


def drive(stack, tick=None, site=None, key=None, w=None, direct=False):
    """Use the original cache for subsequent steps at the edited layer."""
    clean = tick is None
    n = 1 if clean else len(w)
    ids = torch.arange(12, 16) if clean else torch.tensor([13, 14])
    words = ids.repeat(n)
    if not clean:
        w = w.repeat_interleave(2, dim=0)
    prev = [t.expand(p, len(words)) for p in stack.prev]
    count = Counter()
    queries, hidden, states = {}, [], []
    written = None
    for i in range(2):
        ids = words if i == 0 else torch.full_like(words, 5)
        x = stack.ctx.net.w["model.embed_tokens.weight"][ids]
        for j, h in enumerate(SITES):
            net = stack.nets[j]
            cache, inputs, q = g.project(net, prev[j], x, count)
            prev[j] = cache
            states.extend((cache.state, cache.tail))
            source, delta = cache.state, None
            if clean:
                queries[i, h] = g.s.unit(q)[CONFLICT, 0]
            elif i == tick and h == site:
                if direct:
                    delta = reduced(q, key, w)
                else:
                    source = temporary(cache.state, key, w)
                    written = source[:, 0].clone()
            x = g.emit(net, h, x, inputs, q, source, count, delta, "direct")
        hidden.append(x.reshape(n, -1, x.shape[-1]))
    return Trace(torch.stack(hidden), queries, tuple(states), written)


def choose(features, y):
    counts = torch.zeros((2, len(SITES)), dtype=torch.long)
    folds = torch.arange(len(y)) % 3
    for k in range(3):
        val = folds == k
        for j, h in enumerate(SITES):
            for i, x in enumerate(features[h]):
                head = u.fit(x[~val], y[~val])
                counts[i, j] += (u.labels(u.scores(head, x[val])) == y[val]).sum()
    return counts, [SITES[j] for j in counts.argmax(-1).tolist()]


class Model(NamedTuple):
    clean: torch.Tensor
    keys: dict
    counts: torch.Tensor
    route: list
    heads: dict
    residuals: list


def train(stack, pairs, source, y):
    # Training sees uncorrupted transmissions only, not the latent channel.
    w = weights(pairs, source)
    plain = drive(stack)
    keys = {k: key_fit(q) for k, q in plain.queries.items()}
    residuals = [
        [
            float((plain.queries[i, h] @ keys[i, h] - u.SIGNS[CONFLICT, 0]).abs().max())
            for h in SITES
        ]
        for i in range(2)
    ]
    x, early = {}, {}
    for h in SITES:
        now = drive(stack, 0, h, keys[0, h], w)
        later = drive(stack, 1, h, keys[1, h], w)
        x[h] = torch.stack((now.hidden[0], later.hidden[1]))
        early[h] = now.hidden[1]
    target = y[:, CONFLICT]
    counts, route = choose(x, target)
    x["early"] = torch.stack((x[route[0]][0], early[route[1]]))
    clean = plain.hidden.expand(-1, len(w), -1, -1)
    x["output"] = u.interactions(clean[:, :, CONFLICT], w)
    heads = {k: [u.fit(z, target) for z in values] for k, values in x.items()}
    # The unedited model has its own ordinary readout on all four combinations.
    heads["base"] = [u.fit(z, y) for z in clean]
    return Model(plain.hidden, keys, counts, route, heads, residuals)


def errors(xs, ys):
    values = [float((x - y).abs().max()) for x, y in zip(xs, ys, strict=True)]
    if not all(math.isfinite(e) for e in values):
        raise ArithmeticError("nonfinite replay")
    return max(values)


class Snapshot(NamedTuple):
    memory: torch.Tensor
    written: torch.Tensor | None
    states: tuple
    hidden: torch.Tensor
    scores: torch.Tensor
    predictions: torch.Tensor


def selected(stack, model, w, direct=False):
    traces, scores = [], []
    for i, h in enumerate(model.route):
        tr = drive(stack, i, h, model.keys[i, h], w, direct)
        traces.append(tr)
        scores.append(u.scores(model.heads[h][i], tr.hidden[i]))
    clean = model.clean.expand(-1, len(w), -1, -1)
    out = u.apply(model.heads["base"], clean)
    out[:, :, CONFLICT] = torch.stack(scores)
    return Snapshot(
        w,
        None if direct else torch.stack([tr.written for tr in traces]),
        tuple(x for tr in traces for x in tr.states),
        torch.stack([tr.hidden for tr in traces]),
        out,
        u.labels(out),
    )


def distance(x, y):
    metrics = {
        "weights": errors([x.memory], [y.memory]),
        "states": errors(x.states, y.states),
        "hidden": errors([x.hidden], [y.hidden]),
        "scores": errors([x.scores], [y.scores]),
        "predictions": int((x.predictions != y.predictions).sum()),
    }
    if x.written is not None and y.written is not None:
        metrics["written"] = errors([x.written], [y.written])
    return metrics


def verify(x, y):
    metrics = distance(x, y)
    if max(metrics.values()) > TOL:
        raise ArithmeticError(f"restoration failed {metrics}")
    return metrics


def predict(stack, model, current):
    w = current.memory
    clean = model.clean.expand(-1, len(w), -1, -1)
    base = u.labels(u.apply(model.heads["base"], clean))
    direct = selected(stack, model, w, direct=True)
    discrepancy = distance(current, direct)
    if max(v for k, v in discrepancy.items() if k != "predictions") > TOL:
        raise ArithmeticError("direct expansion differs")
    pred = {
        "base": base,
        "selected": current.predictions,
        "exact": direct.predictions,
        "swapped": selected(stack, model, w.flip(-1)).predictions,
        "channel": u.channel_rule(w).expand(2, -1, -1),
    }
    if not torch.equal(base[:, :, [0, 3]], current.predictions[:, :, [0, 3]]):
        raise ArithmeticError("edited agreeing signals")
    early = drive(stack, 0, model.route[1], model.keys[0, model.route[1]], w)
    raw = {
        "early": torch.stack(
            (
                u.scores(model.heads["early"][0], current.hidden[0, 0]),
                u.scores(model.heads["early"][1], early.hidden[1]),
            )
        ),
        "removed": torch.stack(
            [
                u.scores(model.heads[h][i], clean[i, :, CONFLICT])
                for i, h in enumerate(model.route)
            ]
        ),
        "output": u.apply(
            model.heads["output"], u.interactions(clean[:, :, CONFLICT], w)
        ),
    }
    for h in SITES:
        by_time = [drive(stack, i, h, model.keys[i, h], w).hidden[i] for i in range(2)]
        raw[f"fixed_{h}"] = u.apply(model.heads[h], by_time)
    for key, value in raw.items():
        pred[key] = base.clone()
        pred[key][:, :, CONFLICT] = u.labels(value)
    return pred, discrepancy


@torch.no_grad()
def audit(seed):
    stack = t.make(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    model = train(stack, *probes(rng, N))
    pairs, source, y = probes(rng, N)
    delivered = source.clone()
    delivered[:, 3].neg_()
    old = delivered[:, 3].clone()

    def replay():
        return selected(stack, model, weights(pairs, delivered))

    before = replay()
    p0, e0 = predict(stack, model, before)
    delivered[:, 3] = source[:, 3]
    after = replay()
    p1, e1 = predict(stack, model, after)
    delivered[:, 3] = old
    withdrawn = verify(before, replay())
    delivered[:, 3] = source[:, 3]
    reapplied = verify(after, replay())
    delivered[:, 0].neg_()
    unrelated = verify(after, replay())
    change = distance(before, after)
    changes = u.evaluate_answers(
        {"selected": after.predictions, "before": before.predictions}, y
    )
    return {
        "seed": seed,
        "validation": model.counts.tolist(),
        "route": model.route,
        "key_residual": model.residuals,
        "before": u.evaluate_answers(p0, y),
        "after": u.evaluate_answers(p1, y),
        "correction": changes,
        "change": change,
        "vs_exact": {"before": e0, "after": e1},
        "restored": {
            "withdrawn": withdrawn,
            "reapplied": reapplied,
            "unrelated": unrelated,
        },
    }


def evaluate():
    return {
        "sites": SITES,
        "queries": u.QUERIES,
        "tools_per_split": N,
        "tolerance": TOL,
        "cases": [audit(seed) for seed in SEEDS],
    }


if __name__ == "__main__":
    t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
