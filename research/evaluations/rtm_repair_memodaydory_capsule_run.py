"""Freeze a synthetic full-width teacher, then measure a two-state continuation."""

import json
import sys
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_capsule_fit import fit, propose
from rtm_repair_memodaydory_capsule_model import Capsule
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_seam_trace import LiveStorage
from rtm_repair_memodaydory_site_fit import _unit

REG = "b9913b319c616624bb17351bc508b4c1c791dff5"
TRAIN = tuple(range(987001, 987009))
TEST = tuple(range(987101, 987109))
KINDS = ("float32", "float64")
ARMS = (
    "fullBase",
    "fullWrite",
    "base",
    "write",
    "reverse",
    "delete",
    "restore",
    "direct",
)
SEED = 987199
REPEATS = 3


def metadata(parent=None):
    return {
        "registration": REG,
        "parent": parent,
        "train": list(TRAIN),
        "evaluation": list(TEST),
        "kinds": list(KINDS),
        "shuffle": SEED,
        "arms": list(ARMS),
        "repeats": REPEATS,
        "threads": 1,
        "chunk": 2,
        "stage": "train" if parent is None else "evaluation",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "target": "fullBase margin > 0, synthetic behavior only",
    }


def _stack(records):
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def group(data, kind):
    return {k[len(kind) + 1 :]: v for k, v in data.items() if k.startswith(kind + "_")}


class Reader(Capsule):
    widths = None

    def layer(self, x, j, cond=None):
        if self.widths is not None:
            self.widths[j] = self._ids.shape[1]
        return super().layer(x, j, cond)


def fixtures(dtype, seeds):
    cfg, w, *_ = fixture(dtype, seeds[0])
    return Reader(cfg, w, chunk=2), [fixture(dtype, s)[2:4] for s in seeds]


def _features(h, p, base):
    phi = np.column_stack(
        (
            _unit(h.astype(float)),
            p["delta"].astype(h.dtype),
            p["level"],
            p["relation"].repeat(2),
            p["message"],
            base,
        )
    )
    if phi.shape != (8, 20) or not np.isfinite(phi).all():
        raise ArithmeticError("Invalid correction inputs")
    return phi


def learn(net, batches):
    records = []
    for inp in batches:
        record = {}

        def observe(j, h, record=record):
            if j == 13:
                record["h"] = h.numpy().copy()

        record["full"] = net.capsule(*inp, None, "full", observe).numpy()
        record["base"] = net.capsule(*inp, None, "pair").numpy()
        records.append(record)
    t = _stack(records)
    w, r = fit(t["h"], t["full"] > 0)
    phi = np.vstack(
        [
            _features(x, propose(x, w, r), s)
            for x, s in zip(t["h"], t["base"], strict=True)
        ]
    )
    y = (t["full"].astype(float) - t["base"].astype(float)).ravel()
    coef = phi.T @ np.linalg.solve(phi @ phi.T + np.eye(len(y)), y)
    return {**t, "w": w, "r": r, "coef": coef}


def predict(net, inp, weights, arm, trace=None, watch=None):
    """An arm sees only its own batch, frozen parameters and unlabelled scores."""
    if arm not in ARMS:
        raise ValueError("Unknown treatment")
    w, r, coef = weights
    mode = "full" if arm in ("fullBase", "fullWrite") else "pair"
    cache = {}

    def observe(j, h):
        if j in (13, 14, 51):
            trace[f"h{j}"] = h.numpy().copy()
        if j == 13:
            trace["before"] = np.int64(watch.span)
            watch.mark()

    def apply(h):
        x = h.numpy()
        signal = propose(x, w, -r if arm == "reverse" else r)
        if arm in ("delete", "restore"):
            signal = propose(x, w, np.zeros_like(r))
            if arm == "restore":
                signal = propose(x, w, r)
        delta = signal["delta"].astype(x.dtype)
        if trace is not None:
            trace["proposal"] = delta.copy()
        if arm == "direct":
            cache["x"], cache["signal"] = x, signal
            return None
        return torch.from_numpy(delta)

    writer = None if arm in ("fullBase", "base") else apply
    observer = None if trace is None else observe
    raw = net.capsule(*inp, writer, mode, observer).numpy()
    final = raw.astype(float)
    if arm == "direct":
        final += _features(cache["x"], cache["signal"], raw) @ coef
    if not np.isfinite(final).all():
        raise ArithmeticError("Nonfinite score")
    if trace is not None:
        trace["raw"] = raw.copy()
        trace.setdefault("proposal", np.zeros_like(trace["h13"]))
    return final


def _trace(net, inp, weights, arm):
    record = {}
    net.widths = np.zeros(52, dtype=np.int64)
    try:
        with LiveStorage() as watch:
            record["final"] = predict(net, inp, weights, arm, record, watch)
            record["after"] = np.int64(watch.span)
            record["peak"] = np.int64(watch.peak)
        record["widths"] = net.widths
        return record
    finally:
        net.widths = None


def evaluate(net, batches, weights, rng):
    for arm in ARMS:
        predict(net, batches[0], weights, arm)
    ns = np.empty((REPEATS, len(batches), len(ARMS)), dtype=np.int64)
    order = np.empty_like(ns)
    scores = np.empty((*ns.shape, 8), dtype=np.float64)
    for rep in range(REPEATS):
        for i, inp in enumerate(batches):
            order[rep, i] = rng.permutation(len(ARMS))
            for slot in order[rep, i]:
                arm = ARMS[slot]
                start = perf_counter_ns()
                row = predict(net, inp, weights, arm)
                ns[rep, i, slot] = perf_counter_ns() - start
                scores[rep, i, slot] = row
    out = _stack(
        [_stack([_trace(net, inp, weights, a) for a in ARMS]) for inp in batches]
    )
    return {**out, "ns": ns, "order": order, "scores": scores}


def load(folder, seal, parent=None):
    path = folder / ("train.json" if parent is None else "eval.json")
    data = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **metadata(parent),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Registry mismatch")
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Nonfinite trace")
    return data


def collect(folder, parent=None):
    if parent is None:
        folder.mkdir()
    else:
        t = load(folder, parent)
    data = {}
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    with patch.object(core, "YN", (1, 2)):
        for kind in KINDS:
            dtype = getattr(torch, kind)
            if parent is None:
                result = learn(*fixtures(dtype, TRAIN))
            else:
                table = group(t, kind)
                weights = tuple(table[k] for k in ("w", "r", "coef"))
                result = evaluate(*fixtures(dtype, TEST), weights, rng)
            data.update({kind + "_" + k: v for k, v in result.items()})
            print("completed", kind, flush=True)
    io.save(
        folder / ("train.json" if parent is None else "eval.json"),
        metadata(parent),
        data,
    )


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise ValueError("Supply a folder and, for evaluation, a training seal")
    collect(Path(sys.argv[1]), *sys.argv[2:])
