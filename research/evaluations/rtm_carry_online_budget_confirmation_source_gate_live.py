"""R5740/41. Train and intervene on a gate between frozen CI reads."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_infer as inference
import rtm_carry_online_budget_confirmation_source_gate_layer as layer
import torch

live = layer.live
REG = "018adfa3332f7d20813732fcdbce9e6f62d7d097"
INPUT = "fa7c52899e1413e4c2a45752a7da929d70534cf232f150ee26c5cf0e098364bf"
WEIGHTS = {
    "qwen": "10bf77e0de9a721334857ba941f50c45f18dada8a57ab379fdbf3a265f893975",
    "gemma": "d283d843b05f06577af53ddccf1f7f41844d36482c88220816afe1c12e856b83",
}
RUN = {"qwen": 5740, "gemma": 5741}
GATES = (*live.METHODS, "directBoth", "mainBoth")
ARMS = (*GATES, "jointOff", "zero", "half", "one", "lag", "wrong", "restored")
FIRST = (*live.METHODS, "direct", "main")
PARAM = (0, 0, 0, 0, 0, 3, 4)
ENDS = (0, 3, 4)
FACTORS = (0.0, 0.5, 1.0)
FP = torch.float64


def inputs(path):
    if live.prior.sha(path) != INPUT:
        raise ValueError("Unrecognized feature-only data")
    with np.load(path) as f:
        if sorted(f.files) != ["restored", "wrong", "x"]:
            raise ValueError("Feature fields")
        items = tuple(torch.from_numpy(f[k]) for k in ("x", "wrong", "restored"))
    for a in items:
        if (
            a.shape != (1469, 2, 8)
            or a.dtype != FP
            or not torch.isfinite(a).all()
            or (a.abs() > 1).any()
        ):
            raise ValueError("Bad gate inputs")
    torch.testing.assert_close(items[0], items[2], rtol=0, atol=0)
    return items


def previous(x, split):
    # The feature exporter rejects ties in each flow's creation times.
    indexes = []
    for i, event in enumerate(x[:, 1, 4].tolist()):
        if i in (0, split):
            last = {}
        if event not in (-1.0, 1.0):
            raise ValueError("Unknown request type")
        indexes.append(last.get(event, -1))
        last[event] = i
    return torch.tensor(indexes, dtype=torch.long)


def batched(func, z):
    return torch.cat([func(part) for part in z.split(32)])


def features(reader, z, kind):
    return batched(lambda part: layer.gate_input(reader, part, kind), z)


def soft_target(logits, y):
    observed = (
        logits.log_softmax(-1).gather(2, y[:, None, None].expand(-1, 3, 1)).squeeze(-1)
    )
    return (4 * observed).softmax(-1) @ logits.new_tensor(FACTORS)


def classify(reader, z, kind, params):
    return batched(lambda part: layer.read(reader, part, kind, params), z)


def fit(reader, x, y, params, seed):
    batch = live.batch_indices(len(x), seed)
    pairs = {j: layer.write_pair(x, params[j]) for j in ENDS}
    observed, targets = {}, {}
    for j, (full, blank) in pairs.items():
        zs = [layer.blend(full, blank, x.new_full((len(x),), g)) for g in FACTORS]
        observed[j] = torch.stack(
            [classify(reader, z, live.METHODS[j], params[j]) for z in zs], 1
        )
        targets[j] = soft_target(observed[j], y)
    ws, hist, features_all = [], [], []
    for k, j in zip(FIRST, PARAM, strict=True):
        f = features(reader, pairs[j][0], k)
        w, h = layer.fit(f, targets[j], batch)
        ws.append(w)
        hist.append(h)
        features_all.append(f)
    return ws, {
        "trainInput": torch.stack(features_all, 1).numpy(),
        "trainLogits": torch.stack(list(observed.values()), 1).numpy(),
        "target": torch.stack(list(targets.values()), 1).numpy(),
        "weight": torch.stack(ws).numpy(),
        "batch": batch,
        "history": np.stack(hist),
    }


@torch.no_grad()
def predict(reader, bundle, params, ws, split):
    x, wrong, restored = bundle
    pairs = {j: layer.write_pair(x, params[j]) for j in ENDS}
    first = [
        features(reader, pairs[j][0], k) for k, j in zip(FIRST, PARAM, strict=True)
    ]
    g = [layer.gate(f, w) for f, w in zip(first, ws, strict=True)]
    lag = previous(x, split)
    stale = torch.where(lag >= 0, g[0][lag.clamp(min=0)], 0.5)
    g += [g[0], *(x.new_full((len(x),), v) for v in FACTORS), stale]
    sources = [pairs[j] for j in PARAM] + [pairs[0]] * 5
    for obs in (wrong, restored):
        pair = layer.write_pair(obs, params[0])
        f = features(reader, pair[0], "hidden")
        first.append(f)
        g.append(layer.gate(f, ws[0]))
        sources.append(pair)
    zs = [layer.blend(*pair, a) for pair, a in zip(sources, g, strict=True)]
    logits, second = [], []
    for i, z in enumerate(zs):
        j = PARAM[i] if i < len(PARAM) else 0
        kind = "main" if ARMS[i] == "jointOff" else live.METHODS[j]
        h = features(reader, z, kind)
        second.append(h[:, 16:])
        logits.append(live.prior.logit(z, h[:, 16:], params[j]))
    for group in (g, zs, logits):
        torch.testing.assert_close(group[0], group[-1], atol=1e-8, rtol=0)
    for index, src in ((8, pairs[0][1]), (10, pairs[0][0])):
        torch.testing.assert_close(zs[index], src, atol=1e-14, rtol=0)
    torch.testing.assert_close(zs[0], zs[7], atol=0, rtol=0)
    return {
        "g": torch.stack(g, 1).numpy(),
        "writes": torch.stack(zs, 1).numpy(),
        "first": torch.stack(first, 1).numpy(),
        "second": torch.stack(second, 1).numpy(),
        "logits": torch.stack(logits, 1).numpy(),
        "lag": lag.numpy(),
    }


def run(name, model, weights, training, observations, out):
    if live.prior.sha(weights) != WEIGHTS[name]:
        raise ValueError("Unrecognized head")
    params = inference._parameters(name, weights)
    x, y = live.read(training)
    out.mkdir(parents=True, exist_ok=True)
    reader = live.prior.Live(name, model, out)
    fitted, train_records, infer_records, seconds = [], [], [], []
    for seed, p in zip(live.SEEDS, params, strict=True):
        start = perf_counter()
        ws, record = fit(reader, x, y, p, seed)
        seconds.append([perf_counter() - start])
        fitted.append(ws)
        train_records.append(record)
        print(name, seed, "trained", seconds[-1][0], flush=True)
    bundle = inputs(observations)
    for i, (ws, p) in enumerate(zip(fitted, params, strict=True)):
        start = perf_counter()
        infer_records.append(predict(reader, bundle, p, ws, 730))
        seconds[i].append(perf_counter() - start)
        print(name, i, "predicted", seconds[i][-1], flush=True)
    data = {k: np.stack([r[k] for r in train_records]) for k in train_records[0]}
    data.update(
        {k: np.stack([r[k] for r in infer_records], 1) for k in infer_records[0]}
    )
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ArithmeticError("Nonfinite gate run")
    rows = np.arange(8)
    check = reader.finish(torch.from_numpy(data["writes"][rows, rows // 3, 0]))
    path = out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-ci_gate-{name}.json"
    raw = path.with_suffix(".npz")
    common = {
        "run": RUN[name],
        "registration": REG,
        "name": name,
        "weights": WEIGHTS[name],
        "training": live.LOCK,
        "inputs": INPUT,
        "arms": ARMS,
        "seeds": live.SEEDS,
    }
    full = {**common, **data}
    if not raw.exists():
        with raw.open("xb") as stream:
            np.savez_compressed(stream, **full)
    with np.load(raw) as f:
        if set(f.files) != set(full):
            raise ValueError("Wrong archive keys")
        for key, value in full.items():
            np.testing.assert_array_equal(f[key], value)
    result = dict(
        **common,
        raw=live.prior.sha(raw),
        live=check,
        seconds=seconds,
        peakRSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peakRSSUnit="bytes" if sys.platform == "darwin" else "KiB",
        axes={
            "seconds": "seed, fit then prediction, all controls",
            "trainInput": "seed row gate component",
            "trainLogits": "seed row hidden/direct/main fixed level class",
            "target": "seed row hidden/direct/main",
            "weight": "seed gate coefficient with bias last",
            "history": "seed gate step loss/gradient norm",
            "first": "row seed seven gates then wrong and restored component",
            "g/writes/second/logits": "row seed arm [8 by 2 / 16 / class]",
            "lag": "row seed previous row index or -1",
        },
    )
    if not path.exists():
        with path.open("x") as f:
            json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    saved = json.loads(path.read_text())
    if saved["raw"] != result["raw"] or saved["live"]["revision"] != check["revision"]:
        raise ValueError("Gate replay mismatch")
    print(live.prior.sha(path))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    for key in ("model", "weights", "training", "observations", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
