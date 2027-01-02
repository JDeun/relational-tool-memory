"""New paired worlds. The paid read actually removes a detour in a test branch."""

import argparse
import gc
import json
from dataclasses import dataclass

import numpy as np
import torch
from crew_memory import Crew, bridge
from torch.nn import functional as F

SEED = {"a": 480401001, "b": 480501001}


def display(y, normal, paid, flip, error):
    return np.where(paid, normal, y) ^ flip ^ error


def calibrate(rng, n, train):
    reference = rng.integers(2, size=(n, 12))
    flip = rng.integers(2, size=n)
    rate = rng.choice([0.10, 0.30] if train else [0.15, 0.35], size=n)
    symbols = reference ^ flip[:, None] ^ (rng.random((n, 12)) < rate[:, None])
    return np.stack((reference, symbols), 2), flip


def consequence(rng, y, f):
    return ((y == f) & (rng.random(len(y)) < 0.84)) ^ (rng.random(len(y)) < 0.08)


def training(tag):
    rng = np.random.default_rng(SEED[tag])
    n = 12288
    history, flip = calibrate(rng, n, True)
    y, f, normal, paid = rng.integers(2, size=(4, n))
    reply = display(y, normal, paid, flip, rng.random(n) < 0.1)
    z = normal ^ consequence(rng, y, f)
    return history, y, f, paid, reply, z


@dataclass
class Pairs:
    history: np.ndarray
    y: np.ndarray
    f: np.ndarray
    price: np.ndarray
    passive: np.ndarray
    active: np.ndarray
    z: np.ndarray


def twins(tag):
    rng = np.random.default_rng(SEED[tag] + 1)
    n = 256
    history, flip = calibrate(rng, n, False)
    y, f = rng.integers(2, size=(2, n))
    normal = y[:, None] ^ np.arange(2)
    price = rng.choice([0.05, 0.16, 0.26, 0.40], size=n)
    error = rng.random(n) < 0.1
    passive = display(y, y, False, flip, error)
    active = display(y[:, None], normal, True, flip[:, None], error[:, None])
    z = normal ^ consequence(rng, y, f)[:, None]
    return Pairs(history, y, f, price, passive, active, z)


def calibration(history):
    votes = (history[:, :, 0] != history[:, :, 1]).sum(1)
    return abs(votes - 6), (votes > 6).astype(int)


class Direct:
    """Count normalized sensor agreement with Z for each reliability and collision bin."""

    def __init__(self, data):
        history, y, f, paid, reply, z = data
        margin, orientation = calibration(history)
        key = 2 * margin + (f == y)
        good = (reply ^ orientation) == z
        total = np.bincount(key[paid == 1], minlength=14)
        right = np.bincount(key[(paid == 1) & good], minlength=14)
        self.agree = (right + 0.5) / (total + 1.0)
        self.agree[:2] = 0.5

    def predict(self, h, y, f):
        margin, orientation = calibration(h)
        p = self.agree[2 * margin + (y == f)]
        return np.where(np.arange(2) ^ orientation[:, None], p[:, None], 1 - p[:, None])


def update(net, h, y, f, paid, reply, mode):
    s = net.history(h, mode)
    first = net.step(s, 10 + 2 * y + f, mode)
    probe = net.step(first, 4 + 2 * paid + reply, mode, True)
    later = net.step(probe, 8 + y, mode)
    return net.z(later.h)[:, 0]


def fit(block, data, mode, tag):
    torch.manual_seed(SEED[tag] + 2)
    net = Crew(block)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    rows = tuple(torch.from_numpy(a) for a in data)
    for j in range(0, len(data[0]), 128):
        inputs = [a[j : j + 128] for a in rows]
        opt.zero_grad()
        pred = update(net, *inputs[:-1], mode)
        loss = F.binary_cross_entropy_with_logits(pred, inputs[-1].float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net.eval()


@torch.no_grad()
def estimate(net, mode, h, y, f):
    # Predict both potential paid responses without receiving the actual unused response.
    args = [torch.as_tensor(x).repeat_interleave(2, 0) for x in (h, y, f)]
    reply = torch.arange(2).repeat(len(h))
    return (
        update(net, *args, torch.ones_like(reply), reply, mode)
        .sigmoid()
        .reshape(-1, 2)
        .numpy()
    )


def record(p, pairs):
    expected = np.maximum(p, 1 - p).mean(1)
    test = expected - pairs.price > 0.5 + 1e-10
    # No read uses station zero. Only tested rows access the paid display.
    table = (p < 0.5).astype(int)
    chosen = np.zeros_like(pairs.z)
    take = np.flatnonzero(test)
    chosen[take] = table[take[:, None], pairs.active[take]]
    return {
        "p": p.tolist(),
        "test": test.astype(int).tolist(),
        "station": chosen.tolist(),
    }


def run(tag):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = training(tag)
    cases = twins(tag)
    args = cases.history, cases.y, cases.f
    methods = {"direct": record(Direct(data).predict(*args), cases)}
    for name in ("qwen", "gemma"):
        block, _ = bridge(name)
        for fit_mode, reads in (
            ("inside", ("inside", "hold", "negative", "off", "late")),
            ("late", ("late",)),
        ):
            net = fit(block, data, fit_mode, tag)
            for read in reads:
                key = name + "_" + (read if fit_mode == "inside" else "refit")
                methods[key] = record(estimate(net, read, *args), cases)
            del net
        del block
        gc.collect()
    return {
        "tag": tag,
        "cases": {k: x.tolist() for k, x in vars(cases).items()},
        "methods": methods,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=["a", "b"])
    print(
        json.dumps(
            run(parser.parse_args().tag),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
