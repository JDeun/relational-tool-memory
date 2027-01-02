"""R5642/43. Frozen chronological adapter transfer with the same 48 observations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout_replay as replay
import rtm_carry_online_budget_confirmation_source_recurrent as core
import torch

REG = "4275ee701489567a799a5d0f2bb47f65e56b3015"
RUN = {"qwen": 5642, "gemma": 5643}
LOCK = {
    "qwen": "6f8313d0864d0be062817e5f32176d3171fd3bf40039620ec06323c7268806dc",
    "gemma": "e26407dbddcbbe303367beba6e2d2217183464c4b35c96a8a9ce85a47c98d69d",
}


def load(name, path):
    if core.sha(path) != LOCK[name]:
        raise ValueError("Unknown trained parameters")
    with np.load(path) as f:
        np.testing.assert_array_equal(f["names"], core.NAMES)
        np.testing.assert_array_equal(f["grid"], replay.grid((16, 16, 16)).numpy())
        if str(f["name"]) != name or int(f["run"]) != RUN[name] - 10:
            raise ValueError("Wrong backbone")
        return {k: f[k] for k in f.files}


def parameters(data, i, k):
    if k not in core.NAMES:
        raise ValueError("Unknown intervention")
    if k in ("reset", "cut"):
        k = "hidden"
    p = [torch.from_numpy(data[f"param_{i}_{k}_{j}"]) for j in range(5)]
    if any(t.dtype != core.FP or not t.isfinite().all() for t in p):
        raise ValueError("Invalid parameters")
    return p


def match(state, pred, s0, p0):
    errors = []
    for observed, expected in ((state, s0), (pred, p0)):
        x = observed.detach().numpy()
        np.testing.assert_allclose(x, expected, atol=1e-8, rtol=0)
        errors.append(float(abs(x - expected).max()))
    return errors


def run(name, model, path, out):
    from rtm_carry_online_budget_confirmation_source_live import Live

    data = load(name, path)
    grid = replay.grid()
    original = torch.from_numpy(data["grid"]).long()
    live = Live(name, model, out)
    print("loaded", name, live.rms, flush=True)
    raw = {
        "registration": REG,
        "name": name,
        "source": LOCK[name],
        "run": RUN[name],
        "names": core.NAMES,
        "grid": grid.numpy(),
        "lengths": replay.LENGTHS,
    }
    probes, correction, errors, timings = [], [], [], []
    for i in range(3):
        states, preds, err, elapsed = [], [], [], []
        for j, k in enumerate(core.NAMES):
            params = parameters(data, i, k)
            start = perf_counter()
            state0, pred0 = core.catalog(live, params, k, original)
            err.append(
                match(
                    state0, pred0, data[f"states_{i}"][j], data[f"predictions_{i}"][j]
                )
            )
            orig_time = perf_counter() - start
            start = perf_counter()
            state, pred = replay.catalog(live, params, k, grid)
            elapsed.append([orig_time, perf_counter() - start])
            if not (torch.isfinite(state).all() and torch.isfinite(pred).all()):
                raise ArithmeticError("Non-finite output")
            if k == "hidden":
                info, records, signal = replay.audit(live, params, grid, state, pred)
                probes.append(signal)
                correction.append(info)
                raw.update({f"audit_{i}_{key}": v for key, v in records.items()})
            states.append(state.numpy())
            preds.append(pred.numpy())
            print(i, k, err[-1], elapsed[-1], flush=True)
        errors.append(err)
        timings.append(elapsed)
        raw[f"states_{i}"] = np.stack(states)
        raw[f"predictions_{i}"] = np.stack(preds)
    live_doc = live.finish(torch.cat(probes))
    file = out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-layout-{name}.json"
    archive = file.with_suffix(".npz")
    if not archive.exists():
        with archive.open("xb") as fp:
            np.savez_compressed(fp, **raw)
    with np.load(archive) as f:
        if set(f.files) != set(raw):
            raise ValueError("Missing results")
        for key, v in raw.items():
            np.testing.assert_array_equal(f[key], v)
    doc = {
        "run": RUN[name],
        "registration": REG,
        "backbone": name,
        "source": LOCK[name],
        "raw": core.sha(archive),
        "arms": core.NAMES,
        "lengths": replay.LENGTHS,
        "correction": correction,
        "live": live_doc,
        "originalErrors": errors,
        "seconds": timings,
        "axes": {
            "originalErrors": "seed arm (state, prediction) maximum errors against R5632/33",
            "seconds": "seed arm (original, recent) catalog seconds",
            "states": "arm row state",
            "predictions": "arm row (risk, none, afterFirst, afterSecond)",
        },
    }
    if not file.exists():
        with file.open("x") as fp:
            fp.write(
                json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
    previous = json.loads(file.read_text())
    for k, value in doc.items():
        if k not in ("live", "seconds") and previous[k] != json.loads(
            json.dumps(value)
        ):
            raise ValueError("Different replay")
    print(core.sha(file), core.sha(archive))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    for arg in ("model", "input", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.name, args.model, args.input, args.out)
