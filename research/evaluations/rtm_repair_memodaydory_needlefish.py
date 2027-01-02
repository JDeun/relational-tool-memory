"""NEEDLEFISH. Read a posterior with the model's own queries."""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_orca as o
import torch

D = o.DT
SIGMA = 0.5
AXIS = torch.tensor([1.0, -1.0, 0.0], dtype=D) / math.sqrt(2)
HEADS = tuple(f"{i}_{j}" for i in (0, 2, 4) for j in (0, 2))


def plan(base, n=16):
    keys = ("net", "rule", "train", "valid", "wire", "history", "question", "intervene")
    rows = [
        dict(zip(keys, range(b, b + len(keys)), strict=True))
        for b in range(base, base + 50 * n, 50)
    ]
    flat = [v for r in rows for v in r.values()]
    if not all(base <= k < base + 1000 for k in flat) or len(flat) != len(set(flat)):
        raise ValueError("bad seeds")
    return rows


def rng(seed):
    return torch.Generator().manual_seed(seed)


def rand(g, *shape):
    return torch.randn(*shape, dtype=D, generator=g)


def sign(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("nonfinite")
    return torch.where(x >= 0, 1, -1)


def equal(a, b):
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def dot(x, y):
    return (x * y).sum(-1)


def mv(x, y):
    return (x @ y.unsqueeze(-1)).squeeze(-1)


class Record(NamedTuple):
    x: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor

    @property
    def y(self):
        return self.action * self.reward


def encode(obs, w, g, sigma=SIGMA):
    act = (2 * torch.randint(2, obs.shape[:-1], generator=g) - 1).to(torch.int8)
    y = dot(obs, w[:, None]) + sigma * rand(g, *act.shape)
    return Record(obs, act, act * y)


def history(seed, w, count=6):
    g = rng(seed)
    x = rand(g, len(w), count, 2)
    return encode(x[:, :, [0, 0, 1]], w, g)


def init(n):
    return torch.eye(3, 4, dtype=D).repeat(n, 1, 1)


def decode(S):
    lt = S[:, :, :3]
    return mv(lt.mT, S[:, :, 3]), lt.mT @ lt


def delta(S, k, beta, v):
    n = len(S)
    state = S.reshape(n, 3, 2, 2).transpose(1, 2)
    key = k[:, None, None].expand(-1, 1, 2, -1)
    value = v.view(n, 1, 2, 2)
    out = o.g.s.advance(
        state,
        torch.zeros((n, 2), dtype=S.dtype),
        beta[:, None].expand(-1, 2),
        key,
        value,
    )
    return out.transpose(1, 2).reshape(n, 3, 4)


def params(S, x, y, sigma=SIGMA):
    z = mv(S[:, :, :3], x)
    radius = z.norm(dim=-1)
    safe = torch.where(radius > 0, radius, 1)
    d = (sigma**2 + radius**2).sqrt()
    beta = radius.square() / (d * (d + sigma))
    v = torch.zeros_like(S[:, 0])
    v[:, 3] = (d + sigma) * y / (sigma * safe)
    return z / safe[:, None], beta, v


def observe(S, x, y, sigma=SIGMA):
    return delta(S, *params(S, x, y, sigma))


def bayes(mu, P, x, y, sigma=SIGMA):
    t = mv(P, x)
    k = t / (sigma**2 + dot(x, t))[:, None]
    return mu + k * (y - dot(x, mu))[:, None], P - k[:, :, None] * t[:, None, :]


def scan(record, sigma=SIGMA):
    state = init(len(record.x))
    mu, P = decode(state)
    err = 0.0
    for x, y in zip(record.x.unbind(1), record.y.unbind(1), strict=True):
        state = observe(state, x, y, sigma)
        mu, P = bayes(mu, P, x, y, sigma)
        err = max(
            err,
            *(
                float((a - b).abs().max())
                for a, b in zip(decode(state), (mu, P), strict=True)
            ),
        )
    if not err < 1e-9:
        raise ArithmeticError("posterior")
    return state, (mu, P), err


def rule(seed):
    g = rng(seed)
    return rand(g, 8, 3) / math.sqrt(8), rand(g, 8, 3) / (2 * math.sqrt(8))


def response(weights, x, previous):
    a, b = weights
    return torch.tanh(x @ a + previous @ b)


class Tap(NamedTuple):
    net: object
    h: torch.Tensor
    step: object
    j: int


def prefix(stack, n):
    return tuple(o.t.expand(p, n) for p in stack.prev)


def ticket(stack, previous, x, last):
    taps = {}
    features = {"input": torch.cat([x, last], 1)}
    saved = []
    for i, (net, old) in enumerate(zip(stack.nets, previous, strict=True)):
        step = o.project(net, old, x)
        saved.append(step.cache)
        for j in (0, 2):
            name = f"{2 * i}_{j}"
            taps[name] = Tap(net, x, step, j)
            features[name] = step.q[:, j]
        x = o.g.post(net, 2 * i, x, step.gate, o.b.raw(step, step.cache), Counter())
    features["all"] = torch.cat([features[k] for k in HEADS], 1)
    features["output"] = x
    return tuple(saved), taps, features


def plain(stack, cache, x):
    values = []
    for i, (net, old) in enumerate(zip(stack.nets, cache, strict=True)):
        new, x = o.b.native(net, 2 * i, old, x)
        values.append(new)
    return values


def check(saved, reference):
    for a, b in zip(saved, reference, strict=True):
        for v, w in zip(a, b, strict=True):
            if not equal(v, w):
                raise ArithmeticError("unrelated state changed")


def samples(stack, weights, seed, n):
    g = rng(seed)
    cache = prefix(stack, n)
    last = torch.zeros(n, 8, dtype=D)
    feats = []
    targets = []
    for _ in range(2):
        x = rand(g, n, 8)
        cache, _, features = ticket(stack, cache, x, last)
        feats.append(features)
        targets.append(response(weights, x, last) + 0.25 * rand(g, n, 3))
        last = x
    return {k: torch.cat([f[k] for f in feats]) for k in feats[0]}, torch.cat(targets)


def ridge(x, y):
    return torch.linalg.solve(x.T @ x + 1e-3 * torch.eye(x.size(1), dtype=D), x.T @ y)


def calibrate(stack, weights, env, n=768, m=256):
    train, y = samples(stack, weights, env["train"], n)
    valid, t = samples(stack, weights, env["valid"], m)
    fit = {k: ridge(x, y) for k, x in train.items()}
    err = {k: float((valid[k] @ w - t).square().sum()) for k, w in fit.items()}
    return fit, err, min(HEADS, key=err.get)


def read_vector(net, j):
    key = o.g.cache._MIX
    mat = net.w[key + "out_proj.weight"] * net.w[key + "norm.weight"][None]
    return torch.linalg.solve(mat.T, torch.eye(8, dtype=D)[:, j * 2])


def emit(tap, column=None):
    net, h, step, j = tap
    cache = step.cache
    if column is not None:
        state = cache.state.clone()
        state[:, j, :, 0] = column * torch.sign(step.gate[:, 2 * j, None])
        cache = cache._replace(state=state)
    raw = o.b.raw(step, cache)
    # The layer=4 branch of post returns the projection before any following MLP.
    out = o.g.post(net, 4, h, step.gate, raw, Counter())
    return (out - h) @ read_vector(net, j)


def scores(taps, features, fit, selected, S, mu, Sold):
    mass = decode(S)[0]
    col = mass @ fit[selected].T
    where = taps[selected]
    scores = {k: dot(x @ fit[k], mu) for k, x in features.items()}
    scores.update(
        native=emit(where, col),
        contract=dot(features[selected], col),
        direct=scores[selected],
        erase=emit(where, col * 0),
        opposite=emit(where, -col),
        regular=emit(where),
        ignore=emit(where, decode(Sold)[0] @ fit[selected].T),
    )
    return scores


def grade(pred, truth, chosen="native"):
    ref = pred[chosen]
    ok = ref == truth
    out = {}
    for name, data in pred.items():
        hit = data == truth
        row = {"diff": int((ref != data).any(1).sum())}
        for tag, m, b in (
            ("first", hit[:, 0], ok[:, 0]),
            ("second", hit[:, 1], ok[:, 1]),
            ("pair", hit.all(1), ok.all(1)),
        ):
            row[tag] = int(m.sum())
            row[tag + "_fixed"] = int((b & ~m).sum())
            row[tag + "_lost"] = int((m & ~b).sum())
        out[name] = row
    return out


def summary(rows, focus="native"):
    totals = {}
    for k in rows[0]["arms"]:
        d = {
            key: sum(row["arms"][k][key] for row in rows) for key in rows[0]["arms"][k]
        }
        for tag in ("pair", "first", "second"):
            gap = [row["arms"][focus][tag] - row["arms"][k][tag] for row in rows]
            d[tag + "_gap"] = sum(gap)
            d[tag + "_wins"] = sum(x > 0 for x in gap)
            d[tag + "_losses"] = sum(x < 0 for x in gap)
            d[tag + "_loo"] = sum(gap) - max(gap)
        totals[k] = d
    return totals


def append(old, entry):
    return Record(*(torch.cat((a, b), 1) for a, b in zip(old, entry, strict=True)))


def study(env, n=512, train=768, valid=256):
    stack = o.t.make(env["net"])
    weights = rule(env["rule"])
    fit, loss, selected = calibrate(stack, weights, env, train, valid)
    w = rand(rng(env["wire"]), n, 3)
    log = history(env["history"], w)
    old, (mu, P), err = scan(log)
    g = rng(env["question"])
    x = rand(g, n, 8)
    clean = prefix(stack, n)
    cache, taps, features = ticket(stack, clean, x, x * 0)
    first = {
        k: sign(v)
        for k, v in scores(taps, features, fit, selected, old, mu, old).items()
    }

    clean = plain(stack, clean, x)
    check(cache, clean)
    # Only now does a distinct experiment reveal its continuous response.
    extra = encode(AXIS[None, None].expand(n, -1, -1), w, rng(env["intervene"]))
    new = observe(old, extra.x[:, 0], extra.y[:, 0])
    mu2, P2 = bayes(mu, P, extra.x[:, 0], extra.y[:, 0])
    restored = scan(log)[0]
    repeated, _, err2 = scan(append(log, extra))
    if not equal(old, restored) or not equal(new, repeated):
        raise ArithmeticError("state replay")
    x2 = rand(g, n, 8)
    cache2, taps2, features2 = ticket(stack, cache, x2, x)
    after = scores(taps2, features2, fit, selected, new, mu2, old)
    before = scores(taps2, features2, fit, selected, restored, mu, old)
    redo = scores(taps2, features2, fit, selected, repeated, mu2, restored)
    if not equal(before["native"], after["ignore"]) or not equal(
        after["native"], redo["native"]
    ):
        raise ArithmeticError("read replay")
    check(cache2, plain(stack, clean, x2))
    pred = {k: torch.stack((first[k], sign(v)), 1) for k, v in after.items()}
    truth = sign(
        torch.stack(
            (dot(response(weights, x, x * 0), w), dot(response(weights, x2, x), w)), 1
        )
    )
    # The equality constraint rules out evidence favoring either sign before do.
    reference = sign(w @ AXIS)
    actual = sign(decode(new)[0] @ AXIS)
    return {
        "seeds": env,
        "selected": selected,
        "validation_sse": loss,
        "arms": grade(pred, truth),
        "direction_before": int((reference == 1).sum()),
        "direction_after": int((reference == actual).sum()),
        "max_abs": max(err, err2),
        "direction_variance": [
            float((P @ AXIS @ AXIS).mean()),
            float((P2 @ AXIS @ AXIS).mean()),
        ],
        "verified": n,
    }


def report(rows):
    totals = summary(rows)
    return {
        "rows": rows,
        "summary": totals,
        "positions": dict(Counter(r["selected"] for r in rows)),
        "max_abs": max(row["max_abs"] for row in rows),
        **{
            key: sum(r[key] for r in rows)
            for key in ("verified", "direction_before", "direction_after")
        },
        "passes": all(
            min(d["pair_gap"], d["pair_loo"]) > 0
            for k, d in totals.items()
            if k != "native"
        ),
        "note": "16 environments, one rule and one tiny random network each. Each tool has one pair. The native slot receives a linear transform of the estimate and compensates only the sign of the frozen gate. The model supplies its original query. Direction before is the positive tie rule; the orthogonal component has no evidence before intervention. Fixed and lost counts favor native.",
    }


if __name__ == "__main__":
    schedule = plan(2501001)
    o.t.setup()
    print(
        json.dumps(
            report([study(e) for e in schedule]), sort_keys=True, allow_nan=False
        )
    )
