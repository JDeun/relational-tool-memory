"""Blind matched transfer pass. The worker has no tool implementations or test results."""

import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_eval as prior
import torch
from rtm_repair_memodaydory_orbit_model import Orbit
from rtm_repair_memodaydory_orbit_signal import propose, scalar
from rtm_repair_memodaydory_probe_legacy import legacy
from rtm_repair_memodaydory_probe_pass import prepare
from rtm_repair_memodaydory_shift_recheck import plan
from rtm_repair_memodaydory_shift_signal import SITES, direct

REG = "fa6880088aa64729b650e3799233ca36781e91cd"
QUESTIONS = "9043ed7b9f9e07a95b8667f7c33e41e57cccff5e94b33da5174faf05640d1004"
PARAMS = "80377547a73dd6492ca8c5ec8cee6a79025ac409a39651af6691162b92960ff9"
BRANCHES = ("positive", "reverse", "erase", "reapply", "single", "corrected", "linear")
ARMS = (
    *BRANCHES,
    "full",
    "legacy",
    "average",
    "proxy",
    "vote",
    *(f"read{j}" for j in SITES),
    "recent",
    "yes",
    "no",
    "u",
    "g",
    "b",
    "t",
    "target",
    "sum",
    "immediate",
    "virtual",
    "output",
    "late",
    "rawOutput",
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
        "source": 16,
        "exit": 17,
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
        panel.keys() != {"text", "e", "layout"}
        or panel["text"].dtype.kind != "U"
        or panel["text"].shape != (2, 32, 3)
        or panel["e"].shape != (8, 8)
        or panel["e"].dtype != np.int8
        or not np.isin(panel["e"], (-1, 1)).all()
        or panel["layout"].shape != (8, 4)
        or not np.array_equal(np.sort(panel["layout"].ravel()), np.arange(32))
    ):
        raise ValueError("Invalid prior and input archive")
    return panel, fetch("heads", PARAMS), prior.weights(folder)


def signals(p, h, e, heads):
    s = propose(p, h, e, heads)
    wrong = e.copy()
    wrong[::2] *= -1
    bad = propose(p, h, wrong, heads)
    single = propose(p, h, e, heads, single=True)
    wrong[::2] *= -1
    restored = propose(p, h, wrong, heads)
    if any(s[k].tobytes() != restored[k].tobytes() for k in s):
        raise ArithmeticError("Nonreversible signal")
    return {
        **s,
        **{
            name + "_" + k: x[k]
            for name, x in (("bad", bad), ("single", single))
            for k in ("delta", "selected")
        },
    }


def decide(states, e, s, heads, old):
    w = heads["read"]
    bits = scalar(states["h16"], states["erase"], e, s, heads)
    for j, site in enumerate(SITES):
        bits[f"read{site}"] = direct(states[f"h{site}"], w[j]) > 0
    for name in BRANCHES:
        bits[name] = direct(states[name], w[0]) > 0
    bits["full"] = states["margin"] > 0
    bits["legacy"] = states["legacyMargin"] > 0
    for name in ("average", "proxy", "vote"):
        bits[name] = (states["margin"] + old[name]) > 0
    if bits.keys() != set(ARMS):
        raise RuntimeError("Missing baseline")
    return np.stack([bits[name] for name in ARMS])


@torch.no_grad()
def run(net, oldbatch, batch, e, heads, legacy_heads):
    p = net.prior16(*oldbatch).numpy()
    signal = {}
    old = {}

    def writer(h):
        signal.update(signals(p, h.numpy(), e, heads))
        step = signal["delta"]
        return {
            k: torch.from_numpy(v)
            for k, v in {
                "positive": step,
                "reverse": -step,
                "erase": np.zeros_like(step),
                "reapply": step,
                "corrected": signal["bad_delta"],
                "single": signal["single_delta"],
                "linear": signal["linearDelta"],
            }.items()
        }

    def previous(h):
        result = legacy(h, legacy_heads)
        old.update({k: v.numpy() for k, v in result.items() if k != "delta"})
        return result["delta"]

    raw = net.audit(*batch, writer, previous)
    states = {k: v.numpy() for k, v in raw.items()}
    bits = decide(states, e, signal, heads, old)
    if any(not np.array_equal(states[k], signal[k]) for k in ("delta",)):
        raise ArithmeticError("Write or mask changed")
    record = {
        **signal,
        **states,
        "bits": bits,
        "p": p,
        **{"old_" + k: v for k, v in old.items()},
        "lengths": np.stack([b[1][:, 0].numpy() + 1 for b in (oldbatch, batch)]),
    }
    if not all(np.isfinite(v).all() for v in record.values()):
        raise ArithmeticError("Nonfinite states")
    return record


def collect(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU only and empty output required")
    torch.set_num_threads(1)
    panel, heads, previous = archives(dest.parent)
    prior_batches, batches = [prepare(path, text) for text in panel["text"]]
    print("physical inputs verified", prior.bridge.core.REV, flush=True)
    net = Orbit.load(path, chunk=2)
    torch.set_num_threads(6)
    records = []
    for i, (past, current) in enumerate(zip(prior_batches, batches, strict=True)):
        records.append(run(net, past, current, panel["e"][i], heads, previous))
        print("completed batch", i, flush=True)
    data = {k: np.stack([r[k] for r in records]) for k in records[0]}
    data.update(plan(panel["layout"], data["g"], data["b"], data["a"]))
    io.save(dest / "pass.json", {**expected(), "torch": str(torch.__version__)}, data)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
