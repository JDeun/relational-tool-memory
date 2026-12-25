"""Blind matched transfer pass. The worker has no tool implementations or test results."""

import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_eval as prior
import torch
from rtm_repair_memodaydory_probe_legacy import legacy
from rtm_repair_memodaydory_probe_pass import prepare
from rtm_repair_memodaydory_shift_model import Shift
from rtm_repair_memodaydory_shift_recheck import plan
from rtm_repair_memodaydory_shift_signal import SITES, direct, propose, scalar

REG = "e363dd49640c24de06416a92016e67edfaf5f4c1"
QUESTIONS = "5534c0a7c3b4a0ab5bccffab1eb1c3a6b6846b9562162684df7fb51d107de74d"
PARAMS = "ed351d6cb3b2d9068ff1ec6e636ecaa8e691e6a4346482a59859ef44d3149f0d"
BRANCHES = ("positive", "reverse", "erase", "reapply", "single", "corrected")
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
        "source": 25,
        "exit": 31,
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


@torch.no_grad()
def observe(net, ids, loc):
    """One prior prefill through its 25th (zero-based) endpoint only."""
    if (
        net._active
        or net._marks is not None
        or net._recall_request is not None
        or not net.start <= 25 < net.end
        or net._shift_request is not None
    ):
        raise RuntimeError("Expected an idle Dory model with a recurrent source")
    try:
        net._recall_request = ("base", None)
        x = net.encode(net.prepare(ids, loc))
        net._active = True
        x = x + x
        net._encoded = None
        cond = net.conditions(1)[0]
        for j in range(net.start, 26):
            x = net.layer(x, j, cond)
        return x[torch.arange(8), loc[:, 0]].numpy()
    finally:
        net._recall_request = net._recall_trace = None
        net._clear()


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
    bits = scalar(states["h25"], states["erase"], e, s, heads)
    for j, site in enumerate(SITES):
        bits[f"read{site}"] = direct(states[f"h{site}"], w[j]) > 0
    for name in BRANCHES:
        select = s["selected"]
        if name == "single":
            select = s["single_selected"]
        if name == "corrected":
            select = s["bad_selected"]
        fallback = e.copy()
        if name == "corrected":
            fallback[::2] *= -1
        bits[name] = np.where(
            select, direct(states[name], w[SITES.index(31)]) > 0, fallback > 0
        )
    bits["full"] = states["margin"] > 0
    bits["legacy"] = states["legacyMargin"] > 0
    for name in ("average", "proxy", "vote"):
        bits[name] = (states["margin"] + old[name]) > 0
    if bits.keys() != set(ARMS):
        raise RuntimeError("Missing baseline")
    return np.stack([bits[name] for name in ARMS])


@torch.no_grad()
def run(net, oldbatch, batch, e, heads, legacy_heads):
    p = observe(net, *oldbatch)
    signal = {}
    old = {}

    def writer(h):
        signal.update(signals(p, h.numpy(), e, heads))

        def choice(prefix):
            return tuple(
                torch.from_numpy(signal[prefix + k]) for k in ("delta", "selected")
            )

        return (*choice(""), {"corrected": choice("bad_"), "single": choice("single_")})

    def previous(h):
        result = legacy(h, legacy_heads)
        old.update({k: v.numpy() for k, v in result.items() if k != "delta"})
        return result["delta"]

    raw = net.audit(*batch, writer, previous)
    states = {k: v.numpy() for k, v in raw.items()}
    bits = decide(states, e, signal, heads, old)
    if any(not np.array_equal(states[k], signal[k]) for k in ("selected", "delta")):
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
    net = Shift.load(path, chunk=2)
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
