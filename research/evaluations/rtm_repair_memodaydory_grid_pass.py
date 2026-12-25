"""Blind matched transfer pass. The worker has no tool implementations or test results."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_eval as prior
import torch
from rtm_repair_memodaydory_grid_model import BRANCHES, Grid
from rtm_repair_memodaydory_grid_signal import mix, routes, transform
from rtm_repair_memodaydory_probe_legacy import legacy
from rtm_repair_memodaydory_probe_pass import prepare
from rtm_repair_memodaydory_site_fit import _unit

REG = "6799c5584b41df6bda200183f62d6644d9126258"
QUESTIONS = "2ff205631df81a0cbed8d36524de49e0c35da497ca6536ffdf479328721f6acb"
PARAMS = "48da6b98ee8507aca7fc88a0b3bc43b20d71c7af87cee6f2cd20388883be2aa9"
SITES = (11, 16, 20, 22, 25, 27, 31, 42)
RULES = (
    "score",
    "q",
    "singleScore",
    "singleRule",
    "recent",
    "near",
    "ridge",
    "yes",
    "no",
)
ARMS = (
    *BRANCHES,
    "full",
    "legacy",
    "average",
    "proxy",
    "vote",
    *(f"read{j}" for j in SITES),
    *RULES,
    "immediate",
    "virtual",
    "output",
)
CONTROLS = tuple(a for a in ARMS if a not in ("positive", "corrected", "reapply"))


def expected():
    return {
        "registration": REG,
        "questions": QUESTIONS,
        "heads": PARAMS,
        "arms": list(ARMS),
        "controls": list(CONTROLS),
        "sites": list(SITES),
        "source": 11,
        "exit": 20,
        "skip": list(range(12, 20)),
        "checkpoint": prior.bridge.core.REV,
        "legacyWeights": prior.bridge.WEIGHT,
        "legacyParams": prior.PARAMS,
        "backend": "cpu",
        "runtime": "PackedLast",
        "threads": 6,
        "dtype": "float32",
        "chunk": 2,
        "loops": 1,
        "sharedPrefix": True,
        "timedComparison": False,
        "corrected": "injected prior error",
    }


def archives(folder):
    def fetch(name, sha):
        p = folder / (name + ".npz")
        if io.sha(p) != sha:
            raise ValueError("Changed " + name)
        with np.load(p, allow_pickle=False) as f:
            return dict(f)

    panel = fetch("questions", QUESTIONS)
    if (
        panel["text"].shape != (32, 3)
        or panel["text"].dtype.kind != "U"
        or panel["layout"].shape != (8, 4)
        or not np.array_equal(np.sort(panel["layout"].ravel()), np.arange(32))
        or any(
            panel[k].shape != (8, 8) or not np.isfinite(panel[k]).all()
            for k in (
                "q",
                "bad",
                "restored",
                "single",
                "recent",
                "score",
                "near",
                "ridge",
                "singleScore",
            )
        )
        or not np.array_equal(panel["q"], panel["restored"])
    ):
        raise ValueError("Wrong panel")
    return panel, fetch("heads", PARAMS), prior.weights(folder)


def select(panel, i):
    return {k: v[i] for k, v in panel.items() if v.shape == (8, 8)}


def decide(states, s, heads, old):
    w = heads["read"]

    def read(h, j=2):
        return _unit(h.astype(float)) @ w[j]

    scores = {name: read(states[name]) for name in BRANCHES}
    for j, site in enumerate(SITES):
        scores[f"read{site}"] = read(states[f"h{site}"], j)
    scores["full"] = states["margin"]
    scores["legacy"] = states["legacyMargin"]
    for name in ("average", "proxy", "vote"):
        scores[name] = states["margin"] + old[name]
    for k in ("score", "q", "singleScore", "near", "ridge"):
        scores[k] = s[k]
    scores.update(
        yes=np.ones(8),
        no=-np.ones(8),
        recent=np.where(s["recent"], 1.0, -1.0),
        singleRule=s["single"],
    )
    scores["immediate"] = read(states["pre_positive"])
    displacement = states["pre_positive"].astype(float) - states["pre_erase"].astype(
        float
    )
    scores["virtual"] = read(states["erase"].astype(float) + displacement)
    scores["output"] = (
        scores["plus"] + scores["minus"] + s["q"] * (scores["plus"] - scores["minus"])
    ) / 2
    if set(scores) != set(ARMS):
        raise RuntimeError("Missing contrast")
    return np.stack([scores[k] for k in ARMS])


@torch.no_grad()
def run(net, batch, s, heads, legacy_heads):
    pre = {}
    old = {}

    def writer(h):
        result = routes(h, heads, s)
        pre.update({"pre_" + k: v.numpy() for k, v in result.items()})
        return result

    def previous(h):
        result = legacy(h, legacy_heads)
        old.update({k: v.numpy() for k, v in result.items() if k != "delta"})
        return result["delta"]

    raw = net.audit(*batch, writer, previous)
    states = {k: v.numpy() for k, v in raw.items()}
    states.update(pre)
    states["deploy"] = net.deploy(
        *batch, lambda h: mix(*transform(h, heads), s["q"])
    ).numpy()
    scores = decide(states, s, heads, old)
    record = {
        **states,
        "bits": scores > 0,
        "scores": scores,
        **{"old_" + k: v for k, v in old.items()},
        "lengths": batch[1][:, 0].numpy() + 1,
    }
    if not all(np.isfinite(v).all() for v in record.values()):
        raise ArithmeticError("Nonfinite run")
    return record


def decisions(panel, data, manifest):
    # Separately retain raw discrete decisions. Never publish internal states.
    return {
        "passDigest": manifest,
        "protocol": REG,
        "panel": QUESTIONS,
        "arms": list(ARMS),
        "bits": data["bits"].tolist(),
        "pick": panel["pick"].tolist(),
        "conditional": panel["conditional"].tolist(),
        "layout": panel["layout"].tolist(),
        "flip": panel["flip"].tolist(),
    }


def collect(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU only and empty output required")
    torch.set_num_threads(1)
    panel, heads, previous = archives(dest.parent)
    batches = prepare(path, panel["text"])
    print("physical inputs verified", prior.bridge.core.REV, flush=True)
    net = Grid.load(path, chunk=2)
    torch.set_num_threads(6)
    records = []
    for i, current in enumerate(batches):
        records.append(run(net, current, select(panel, i), heads, previous))
        print("completed batch", i, flush=True)
    data = {k: np.stack([r[k] for r in records]) for k in records[0]}
    io.save(dest / "pass.json", {**expected(), "torch": str(torch.__version__)}, data)
    with (dest / "decisions.json").open("x") as f:
        json.dump(
            decisions(panel, data, io.sha(dest / "pass.json")),
            f,
            allow_nan=False,
            sort_keys=True,
        )
        f.write("\n")


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
