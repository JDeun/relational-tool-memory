"""SCANTLING. Train a relational slot with a three-vector evidence prefix."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_deckfit as df
import rtm_repair_memodaydory_forefoot as ff
import torch
from rtm_repair_memodaydory_deckread import cache, cw, j, law, sp, ts

SEEDS = range(1541101, 1541106)
HEADS = ("compact", "full", "empty", "mlp", "output")
RIDGES = ("signed", "interaction")


class Batch(NamedTuple):
    x: torch.Tensor
    cues: torch.Tensor
    mass: torch.Tensor
    table: torch.Tensor
    y: torch.Tensor


def network(seed):
    cfg, w, _ = cw.fixture(seed)
    return cw.Dory(cfg, w, cw.recurrent)


def source(seed, split, forced11=None, change=(False, False)):
    """Factorial assignment belongs to the environment, never to the predictor."""
    rng = torch.Generator().manual_seed(seed * 1000 + 600 + split)
    layout = torch.randperm(8, generator=rng).tolist()
    polarity = torch.randint(2, (8, 2), generator=rng).tolist()
    first, all_obs, truth = [], [], []
    for code, flip in zip(layout, polarity, strict=True):
        bases = (cw.br.XOR, (cw.br.A, cw.br.B)[code // 4])
        outcomes = (
            ((code // 2) % 2, code % 2) if forced11 is None else (forced11, forced11)
        )
        row = [
            cw.record(t, t[3] ^ outcomes[m] ^ int(change[m]), flip[m])
            for m, t in enumerate(bases)
        ]
        a, b, c = zip(*row, strict=True)
        first.append(a)
        all_obs.append(b)
        truth.append(c)
    return cw.Evidence(
        tuple(first), tuple(all_obs), 2 * torch.tensor(truth, dtype=torch.float64) - 1
    )


def cues(read):
    return torch.cat((read.value, read.edit[:, None]), 1)


def unary(t):
    a, b, c, d = t.unbind(-1)
    return ((a == b) & (c == d)) | ((a == c) & (b == d))


def held(x, tools, history, c):
    tokens = x[:, :-1].contiguous()
    read = law.g._read(tokens, c["theta"].expand(len(x), -1), law.g._paths())
    est = law._estimate(
        read.hard_logits,
        read.logits,
        c["table"].expand(len(x), -1, -1, -1),
        tools,
        history,
    )[4]
    return cues(read), df.r.transport(est).joint


def maps(train):
    oof, group, tables, theta = law._train(train)
    return oof, tables[group], {"theta": theta, "table": tables[-1]}


def batch(seed, scenes, c, oof=None, folds=None):
    """One row per condition, hypothesis, input and question. No unary loss."""
    history = law.evidence(seed, 0)
    tables = [cw.infer(source(seed, 0, z).measured) for z in (0, 1)]
    batches = []
    for i, name in enumerate(law.PANELS):
        v = scenes[name]
        if oof is None:
            cue, mass = held(v.x, v.tools, history[name], c)
        else:
            cut = slice(i * len(v.x), (i + 1) * len(v.x))
            read = type(oof)(*(q[cut] for q in oof))
            est = law._estimate(
                read.hard_logits, read.logits, folds[cut], v.tools, history[name]
            )[4]
            cue, mass = cues(read), df.r.transport(est).joint
        for t in tables:
            tab = t[v.tools]
            y = cw.target(v.forced, tab)
            row, m = (~unary(tab)).nonzero(as_tuple=True)
            batches.append(Batch(v.x[row], cue[row], mass[row], tab[row, m], y[row, m]))
    return Batch(*(torch.cat(a) for a in zip(*batches, strict=True)))


def direct(mass, t):
    return j.direct(mass, t[:, None])[:, 0]


def features(signed, cue, kind):
    bias = torch.ones_like(signed[:, :1])
    if kind == "signed":
        return torch.cat((bias, signed), 1)
    if kind != "interaction":
        raise ValueError(kind)
    product = (signed[:, :, None] * cue.flatten(1)[:, None]).flatten(1)
    return torch.cat((bias, signed, product), 1)


def ridge(x, y):
    eye = torch.eye(x.shape[1], dtype=x.dtype)
    return torch.linalg.solve(x.T @ x + eye, x.T @ y)


def designs(net, b):
    x = cw.memory(b.mass, b.table[:, None])[:, 0]
    states = {"compact": ff.stream(net, b.cues), "full": ff.stream(net, b.x[:, :-1])}
    states["empty"] = cache.Cache(*(torch.zeros_like(z) for z in states["compact"]))
    clean = net.layer(b.x, 0)[:, -1]
    return x, states, clean


def head(net, x, states, clean, c, k):
    kind = {"output": "outProduct", "mlp": "mlpDirect"}.get(k, "internal")
    args = (net, states.get(k, states["compact"]), clean, x)
    if k not in c:
        return args, kind
    return sp.forward(*args, c[k], kind)


def train(net, b, c):
    x, states, clean = designs(net, b)
    for key in HEADS:
        args, kind = head(net, x, states, clean, c, key)
        c[key], _ = sp.learn(*args, b.y, kind)
    for key in RIDGES:
        c[key] = ridge(features(x[:, 4:], b.cues, key), b.y)


def calibrate(net, b, c):
    x, states, clean = designs(net, b)
    z = {k: head(net, x, states, clean, c, k) for k in HEADS}
    for key in RIDGES:
        z[key] = features(x[:, 4:], b.cues, key) @ c[key]
    s = direct(b.mass, b.table)
    group = ts.group(s[:, None], b.table[:, None])[:, 0]
    for k, y in z.items():
        c[k + "Alpha"] = torch.stack(
            [ts.slope(s[q], y[q], b.y[q]) for q in (group == j for j in range(4))]
        )


def load(row):
    return {k: torch.tensor(t, dtype=torch.float64) for k, t in row.items()}


@torch.no_grad()
def trial(seed):
    net = network(seed)
    scenes = law.scene(seed, 0, ordinary=True)
    out, folds, c = maps(scenes)
    train(net, batch(seed, scenes, c, out, folds), c)
    other = seed + 10000000
    calibrate(net, batch(other, law.scene(other, 0, ordinary=True), c), c)
    if not all(w.dtype == torch.float64 and w.isfinite().all() for w in c.values()):
        raise ArithmeticError("Invalid parameters")
    return {k: x.tolist() for k, x in c.items()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed: trial(seed) for seed in SEEDS}, sort_keys=True, allow_nan=False
        )
    )
