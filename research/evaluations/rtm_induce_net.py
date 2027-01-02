"""Per-record recurrent relation scores for prefix expansion."""

import base64
import hashlib
import itertools
import random
from functools import lru_cache

import numpy as np
import torch
from rtm_induce_lang import extend
from rtm_induce_tasks import error, inputs, split
from torch import nn
from torch.nn import functional as F

W = 24
TRAIN = (256, 128)


@lru_cache(maxsize=24000)
def props(x):
    if not x:
        return (0.0,) * 12
    n = len(x)
    return (
        n / 7,
        x[0] / 8,
        x[-1] / 8,
        min(x) / 8,
        max(x) / 8,
        sum(x) / (8 * n),
        sum(map(abs, x)) / (8 * n),
        sum(t > 0 for t in x) / n,
        sum(t % 2 for t in x) / n,
        len(set(x)) / n,
        float(all(a <= b for a, b in itertools.pairwise(x))),
        float(0 in x),
    )


@lru_cache(maxsize=48000)
def compare(x, y):
    v = max(1, len(x), len(y))
    return (
        float(x == y),
        float(len(x) == len(y)),
        float(len(x) < len(y)),
        float(sum(x) == sum(y)),
        len(set(x) & set(y)) / v,
        sum(a == b for a, b in zip(x, y)) / v,
        sum(a < b for a, b in zip(x, y)) / v,
        sum(abs(a - b) for a, b in zip(x, y)) / (8 * v),
    )


@lru_cache(maxsize=32000)
def features(x, z, y):
    return props(x) + props(z) + props(y) + compare(x, y) + compare(z, y)


D = 52


def encode(rows, signature, history, extra):
    result = [features(signature[i], rows[i][1], y) for i, y in enumerate(history)]
    if extra is not None:
        i, y = extra
        result.append(features(signature[i], rows[i][1], y))
    else:
        result.append((0.0,) * D)
    return result


def batch(seed, count, size):
    gen = random.Random(seed + 3)
    codes = split()[0]
    for _ in range(count):
        x = np.empty((size, 3, 4, D), dtype="f")
        flags = []
        labels = []
        for i in range(size):
            rows = inputs(gen, 4)
            code = gen.choice(codes)
            labels.append(code)
            chain = [tuple(row[0] for row in rows)]
            for op in code:
                chain.append(extend(op, chain[-1], rows))
            answers = chain[-1]
            hist = answers[:3]
            if gen.random() < 0.5:
                hist = error(gen, hist)
            extra = (3, answers[3]) if gen.random() < 0.5 else None
            flags.append(float(extra is not None))
            for k in range(3):
                x[i, k] = encode(rows, chain[k], hist, extra)
        yield torch.from_numpy(x), torch.tensor(flags)[:, None], torch.tensor(labels)


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(D, W)
        self.gates = nn.Linear(2 * W, 2 * W)
        self.mid = nn.Linear(3 * W + 4, 64)
        self.head = nn.Linear(64, 36)

    def forward(self, f, h, flag, depth, mode):
        if mode == "reset":
            h = torch.zeros_like(h)
        elif mode == "shuffle":
            h = torch.cat((h[:, :3].roll(1, 1), h[:, 3:]), dim=1)
        v = F.silu(self.input(f))
        gate, value = self.gates(torch.cat([v, h], dim=2)).chunk(2, -1)
        h = h + torch.sigmoid(gate) * (value.tanh() - h)
        d = flag.new_zeros((len(h), 3))
        d[:, depth] = 1.0
        pooled = torch.cat(
            (h[:, :3].mean(1), h[:, :3].amax(1), h[:, 3] * flag, flag, d), dim=1
        )
        return self.head(F.silu(self.mid(pooled))).view(-1, 3, 12), h


def outside(params, f, h, flag, depth):
    def affine(x, name):
        return F.linear(x, params[name + ".weight"], params[name + ".bias"])

    x = F.silu(affine(f, "input"))
    z = affine(torch.cat([x, h], -1), "gates")
    new = h + z[:, :, :W].sigmoid() * (torch.tanh(z[:, :, W:]) - h)
    one = torch.eye(3)[depth].expand(len(h), 3)
    pool = torch.cat(
        [new[:, :3].mean(1), new[:, :3].amax(1), new[:, 3] * flag, flag, one], 1
    )
    return affine(F.silu(affine(pool, "mid")), "head").view(-1, 3, 12), new


def init(seed):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    models = [Scorer(), Scorer()]
    models[1].load_state_dict(models[0].state_dict())
    return models


def fit(seed, shape=TRAIN):
    models = init(seed)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.006, foreach=False) for m in models]
    trace = []
    digest = hashlib.sha256()
    for x, flag, labels in batch(seed, *shape):
        for a in (x, flag, labels):
            digest.update(a.numpy().tobytes())
        losses = []
        for m, opt, mode in zip(models, opts, ("memory", "reset"), strict=True):
            h = torch.zeros(len(x), 4, W)
            loss = 0
            for level in range(3):
                y, h = m(x[:, level], h, flag, level, mode)
                # Every depth learns the next opcode; the root also forecasts later opcodes.
                loss = loss + F.cross_entropy(y[:, level], labels[:, level])
                if level == 0:
                    loss = loss + 0.5 * F.cross_entropy(
                        y[:, 1:].reshape(-1, 12), labels[:, 1:].reshape(-1)
                    )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        trace.append(losses)

    def save(m):
        return {
            k: base64.b64encode(v.detach().numpy().astype("<f4").tobytes()).decode()
            for k, v in m.named_parameters()
        }

    return [m.eval() for m in models], {
        "trace": trace,
        "digest": digest.hexdigest(),
        "weights": list(map(save, models)),
    }
