"""R5655/56. Learn the recurrent writers on the previously frozen broad readout task."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout as layout
import rtm_carry_online_budget_confirmation_source_readout as readout
import rtm_carry_online_budget_confirmation_source_writer_fit as trainer
import torch

replay, core = layout.replay, layout.core
REG = "84290110a6a0e5e1e436d98aed79ecfdd1ac8a7d"
RUN = {"qwen": 5655, "gemma": 5656}
LAYOUT = {
    "qwen": "826ecd90b5f21f7c20b3604d504fe8171aa1cf85adb1e5e0d68ede7ae63dd43b",
    "gemma": "04f7cd8cb51b81d3fa06a74f4c9548cedaa998ec6d02662ec0c311bcf98b13a0",
}
COUNTS = "ed180391e4d937646e6ce8aaaa536ef60bbe551175be1cb249a48a7449a6451a"
EXPANDED = "f785af69f6a819a093f8ed7996d61afeec3311daf44b3d929c48123a2266c33a"


def hashes(name):
    return (layout.LOCK[name], LAYOUT[name], COUNTS, EXPANDED)


def inputs(name, folder):
    stem = "rtm-autoresearch-"
    suffixes = (
        f"{RUN[name] - 23}-confirmation-source-distilled-{name}",
        f"{RUN[name] - 13}-confirmation-source-layout-{name}",
        "5645-confirmation-source-retune",
        "5651-confirmation-source-expanded",
    )
    paths = [folder / (stem + k + ".npz") for k in suffixes]
    for path, digest in zip(paths, hashes(name), strict=True):
        if core.sha(path) != digest:
            raise ValueError(f"Unknown training material: {path.name}")
    base = layout.load(name, paths[0])
    grid = replay.grid()
    with np.load(paths[1]) as x, np.load(paths[2]) as a, np.load(paths[3]) as b:
        np.testing.assert_array_equal(x["names"], core.NAMES)
        np.testing.assert_array_equal(x["grid"], grid.numpy())
        np.testing.assert_array_equal(a["grid"], grid.numpy())
        np.testing.assert_array_equal(b["learned"][:4], core.TRAIN)
        if str(b["arms"][-1]) != "broad":
            raise ValueError("Missing teacher")
        states = np.stack([x[f"states_{i}"][:4] for i in range(3)])
        counts = a["counts"]
        np.testing.assert_array_equal(counts, b["trainingCounts"])
        np.testing.assert_array_equal(counts.sum(1), np.full(3, 3072))
        # Exclude every teacher label at a held-out row before building minibatches.
        targets = np.where(counts > 0, b[name + "_predictions"][:, -1], np.nan)
        theta = b[name + "_theta"][:, :4]
    return base, grid, states, counts, targets, theta


def risk_params(params, theta):
    result = [v.detach().clone() for v in params]
    result[3][:, 0] = torch.from_numpy(theta[:8])
    result[4][0] = float(theta[8])
    return result


def fit_seed(live, name, grid, base, states, counts, teacher, theta, i):
    raw = {}
    trained = {}
    predictions, pre_refit, all_states, seconds = [], [], [], []
    for j, kind in enumerate(core.NAMES):
        adapt = 0.0
        if kind in core.TRAIN:
            params = layout.parameters(base, i, kind)
            t = perf_counter()
            updated, history, order = trainer.train(
                live, kind, i, params, grid, states[j], counts, teacher, theta[j]
            )
            adapt = perf_counter() - t
            np.testing.assert_array_equal(
                updated[3][:, 1:].numpy(), params[3][:, 1:].numpy()
            )
            np.testing.assert_array_equal(updated[4][1:].numpy(), params[4][1:].numpy())
            if j:
                np.testing.assert_array_equal(raw[f"order_{i}"], order)
            raw[f"order_{i}"] = order
            raw[f"loss_{i}_{kind}"] = history
            trained[kind] = updated
        else:
            updated = trained["hidden"]
        t = perf_counter()
        state, before = replay.catalog(live, updated, kind, grid)
        catalog = perf_counter() - t
        t = perf_counter()
        if kind in core.TRAIN:
            fitted = readout.fit(state.numpy(), counts, teacher)
            final = risk_params(updated, fitted)
            raw[f"theta_{i}_{kind}"] = fitted
            for k, param in enumerate(updated):
                raw[f"param_{i}_{kind}_{k}"] = param.numpy()
        else:
            final = risk_params(updated, raw[f"theta_{i}_hidden"])
        pred = core.read(state, final)
        refit = perf_counter() - t
        if not all(torch.isfinite(v).all() for v in (state, before, pred)):
            raise ArithmeticError("Nonfinite writer")
        if kind == "hidden":
            correction, audit, probe = replay.audit(live, final, grid, state, pred)
            raw.update({f"audit_{i}_{key}": value for key, value in audit.items()})
        predictions.append(pred.numpy())
        pre_refit.append(before.numpy())
        all_states.append(state.numpy())
        seconds.append([adapt, catalog, refit])
        print(name, i, kind, seconds[-1], flush=True)
    raw[f"states_{i}"] = np.stack(all_states)
    raw[f"predictions_{i}"] = np.stack(predictions)
    raw[f"before_{i}"] = np.stack(pre_refit)
    return raw, correction, probe, seconds


def run(name, model, folder, out):
    from rtm_carry_online_budget_confirmation_source_live import Live

    base, grid, states, counts, teacher, theta = inputs(name, folder)
    live = Live(name, model, out)
    print("ready", name, live.rms, flush=True)
    raw = {
        "run": RUN[name],
        "registration": REG,
        "names": core.NAMES,
        "name": name,
        "sources": hashes(name),
        "grid": grid.numpy(),
        "lengths": replay.LENGTHS,
        "fields": trainer.FIELDS,
    }
    probes, correction, seconds = [], [], []
    for i in range(3):
        data, record, z, cost = fit_seed(
            live, name, grid, base, states[i], counts[i], teacher[i], theta[i], i
        )
        raw.update(data)
        correction.append(record)
        probes.append(z)
        seconds.append(cost)
    audit = live.finish(torch.cat(probes))
    dest = out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-writer-{name}.json"
    archive = dest.with_suffix(".npz")
    if not archive.exists():
        with archive.open("xb") as f:
            np.savez_compressed(f, **raw)
    with np.load(archive) as f:
        if set(f.files) != set(raw):
            raise ValueError("Missing writer arrays")
        for k, v in raw.items():
            np.testing.assert_array_equal(f[k], v)
    doc = {
        "run": RUN[name],
        "registration": REG,
        "backbone": name,
        "sources": hashes(name),
        "raw": core.sha(archive),
        "arms": core.NAMES,
        "lengths": replay.LENGTHS,
        "fields": trainer.FIELDS,
        "training": {
            "steps": 96,
            "batch": 32,
            "lr": 0.001,
            "clip": 1,
            "timingPenalty": 0.1,
            "ridge": readout.PENALTY,
        },
        "correction": correction,
        "live": audit,
        "seconds": seconds,
        "axes": {
            "seconds": "seed arm (optimizer including backward, catalog, head refit) seconds",
            "predictions": "arm row (risk, none, afterFirst, afterSecond) after refit",
            "before": "predictions before refit",
            "states": "arm row state",
            "param": "trained torch parameters before refit; timing stays fixed",
            "theta": "final eight risk weights then bias",
            "order": "step batch",
            "loss": "step field",
        },
    }
    if not dest.exists():
        with dest.open("x") as f:
            f.write(
                json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
                + "\n"
            )
    locked = json.loads(dest.read_text())
    for k, v in doc.items():
        if k not in ("live", "seconds") and locked[k] != json.loads(json.dumps(v)):
            raise ValueError("Replay mismatch")
    print(core.sha(dest), core.sha(archive))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    for k in ("model", "input", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.name, args.model, args.input, args.out)
