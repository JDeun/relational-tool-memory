"""After remote sealing, fit a write and direct proxies from the training panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_fit as fit
import rtm_repair_memodaydory_slope_run as run
from rtm_repair_memodaydory_bridge_check import _evidence, _polarity
from rtm_repair_memodaydory_slope_prepare import SEEDS, targets


def amplitude(h42, relation, theta):
    o, r, cap, _ = _evidence(h42, relation.astype(np.float64), theta.astype(np.float64))
    g = np.where(abs(r) >= 0.25, np.clip(r, -1.0, 1.0), 0.0)
    signs = _polarity(o, g)
    scale = cap * abs(g)[..., None] * signs
    return scale.reshape(-1), g


def separate_bounds(original, replay):
    """Also enforce the two bounds individually, including exact zero."""
    base = original.astype(np.float64)
    diff = np.abs(replay.astype(np.float64) - base)
    nonzero = base != 0
    relative = diff[nonzero] / np.abs(base[nonzero])
    absolute_failures = int(np.count_nonzero(diff > run.TOL))
    relative_failures = int(np.count_nonzero(diff > run.TOL * np.abs(base)))
    sign_failures = int(np.count_nonzero(np.sign(original) != np.sign(replay)))
    return {
        "absoluteFailures": absolute_failures,
        "relativeFailures": relative_failures,
        "maxRelativeNonzero": float(relative.max(initial=0)),
        "zeroMismatches": int(np.count_nonzero(diff[~nonzero])),
        "signFailures": sign_failures,
        "independentBounds": not (
            absolute_failures or relative_failures or sign_failures
        ),
    }


def train(folder, seal, readout, output):
    path = folder / "slope.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if (
        any(info.get(k) != v for k, v in run.expected().items())
        or io.sha(folder / "train.npz") != run.TRAIN
    ):
        raise ValueError("Wrong capture")
    if io.sha(readout) != run.bridge.WEIGHT:
        raise ValueError("Wrong historical heads")
    for b in range(8):
        batch = {k: raw[k][b] for k in (*run.FIELDS, *run.bridge.TIMING)}
        batch.update(briefLengths=raw["briefLengths"][b], lengths=raw["lengths"][1, b])
        run.validate(batch, raw, b)
    repeated = {k[7:]: v for k, v in raw.items() if k.startswith("repeat_")}
    run.validate(repeated, raw, 0)
    repeat = all(raw[k][0].tobytes() == repeated[k].tobytes() for k in run.FIELDS)
    status = run.assess(*(raw[k] for k in run.FIELDS))
    status.update(separate_bounds(raw["original"], raw["replay"]))
    status.update(
        repeatExact=repeat,
        seal=seal,
        registration=run.REG,
        usable=bool(status["valid"] and status["independentBounds"] and repeat),
        seconds=(raw["ns"] / 1e9).tolist(),
        peakMiB=(raw["peak"] / 2**20).tolist(),
        extraMiB=((raw["peak"] - raw["baseline"]) / 2**20).tolist(),
        tokens=int(raw["briefLengths"].sum()),
        padded=int(8 * raw["briefLengths"].max(1).sum()),
    )
    if not status["usable"]:
        return status
    with np.load(readout, allow_pickle=False) as w:
        a, g = amplitude(raw["h42"], w["relation"], w["orientation"])
    yes, conflict, _ = targets(SEEDS[0])
    args = (
        raw["h42"].reshape(64, -1),
        raw["gradient"].reshape(64, -1),
        raw["original"].flatten(),
        yes.flatten(),
        a,
    )
    params = fit.fit(*args)
    result = fit.verify(*args, params)
    if output.exists():
        raise FileExistsError(output)
    with output.open("xb") as f:
        np.savez(f, **params)
    status.update(
        fit=result,
        parameters=io.sha(output),
        relationUsed=int(np.count_nonzero(g)),
        relationCorrect=int(((g != 0) & ((g > 0) == conflict)).sum()),
        activePairs=int(np.count_nonzero(a[::2])),
        maximumAmplitude=float(abs(a).max()),
    )
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("readout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seal", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            train(args.folder, args.seal, args.readout, args.output),
            allow_nan=False,
            sort_keys=True,
        )
    )
