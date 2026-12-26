"""Synthetic 23-layer decision path; the untouched model reads layer 31 too."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_site_fit import _unit
from rtm_repair_memodaydory_site_model import Sites
from rtm_repair_memodaydory_skipblock_fit import estimate, train
from rtm_repair_memodaydory_skipblock_model import SkipBlock

REG = "9fc2a8a23017f548cabfd2b3b5d96b5188ee5da4"
TRAIN = tuple(range(987301, 987309))
TEST = tuple(range(987401, 987409))
ARMS = ("skip", "own", "write", "reverse", "erase", "reapply")
DTYPES = ("float32", "float64")


def configuration():
    return {
        "registration": REG,
        "training": list(TRAIN),
        "check": list(TEST),
        "arms": list(ARMS),
        "threads": 1,
        "chunk": 2,
        "synthetic": True,
        "layers": [16, 25, 31],
        "skipped": list(range(17, 26)),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def stack(records):
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def reference(model, example):
    ids, loc = example
    _, trace = model.sites(ids, loc, (16, 25, 31))
    token = ids[torch.arange(8), loc[:, 0]]
    return {
        "source": trace[16].numpy(),
        "middle": trace[25].numpy(),
        "end": trace[31].numpy(),
        "token": token.numpy(),
    }


def branch(model, example, fit, mode):
    log = {}

    def writer(j, h):
        if j != 16 or mode not in ARMS:
            raise ValueError("Unexpected site")
        source = h.numpy()
        own, extra, q = estimate(source, fit)
        delta = own.copy()
        if mode == "skip":
            delta.fill(0)
        elif mode in ("write", "reapply"):
            delta += extra
        elif mode == "reverse":
            delta -= extra
        elif mode == "erase":
            delta += np.zeros_like(extra)
        raw = delta.astype(source.dtype)
        post = np.where(raw != 0, source + raw, source)
        log.update(source=source, post=post, delta=raw, extra=extra, q=q)
        return torch.from_numpy(raw)

    def select(j, h):
        if j != 31:
            raise ValueError("Unexpected read")
        log["end"] = h.numpy()
        return torch.zeros(8, dtype=torch.bool)

    keep, margin = model.skip(*example, writer, select)
    if keep.numel() or margin.numel():
        raise AssertionError("Unexpected continuation")
    return log


@torch.no_grad()
def sweep(dtype):
    cfg, w, *_ = fixture(dtype, TRAIN[0])
    full = Sites(cfg, w, chunk=2)
    short = SkipBlock(cfg, w, chunk=2)
    learn = [fixture(dtype, s)[2:4] for s in TRAIN]
    check = [fixture(dtype, s)[2:4] for s in TEST]
    a = stack([reference(full, x) for x in learn])
    fit = train(a["source"], a["middle"], a["end"], a["token"] % 2 == 1)
    b = stack([reference(full, x) for x in check])
    observed = stack([stack([branch(short, x, fit, m) for x in check]) for m in ARMS])
    out = {}
    for tag, items in (("train", a), ("fit", fit), ("test", b), ("branch", observed)):
        out.update({tag + "_" + k: v for k, v in items.items()})
    return out


def collect(folder):
    arrays = {}
    torch.set_num_threads(1)
    with patch.object(core, "YN", (1, 2)):
        for name in DTYPES:
            arrays.update(
                {name + "_" + k: v for k, v in sweep(getattr(torch, name)).items()}
            )
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ArithmeticError("Nonfinite results")
    io.save(folder / "block.json", configuration(), arrays)


def error(x, ref):
    return float(
        np.square(x.astype(float) - ref.astype(float)).sum()
        / np.square(ref.astype(float)).sum()
    )


def score(arrays):
    def match(x, y):
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            raise ValueError("Unexpected restoration or coefficient change")

    fit = train(
        *(arrays["train_" + k] for k in ("source", "middle", "end")),
        arrays["train_token"] % 2 == 1,
    )
    for k, v in fit.items():
        match(arrays["fit_" + k], v)
    for h in arrays["branch_source"]:
        match(h, arrays["test_source"])
    for key in ("post", "delta", "end"):
        states = arrays["branch_" + key]
        for a, b in (("own", "erase"), ("write", "reapply")):
            match(states[ARMS.index(a)], states[ARMS.index(b)])
    base = arrays["test_end"]
    y = arrays["test_token"] % 2 == 1
    w = fit["direction"]

    def results(z):
        correct = (_unit(z.astype(float)) @ w > 0) == y
        return {
            "hits": int(correct.sum()),
            "both": int(correct.reshape(32, 2).all(axis=1).sum()),
            "endError": error(z, base),
        }

    arms = {"full": results(base)}
    for i, k in enumerate(ARMS):
        arms[k] = {
            **results(arrays["branch_end"][i]),
            "middleError": error(arrays["branch_post"][i], arrays["test_middle"]),
        }
    j = ARMS.index("own")
    arms["virtual"] = results(
        arrays["branch_end"][j].astype(float) + arrays["branch_extra"][j]
    )
    write = arms["write"]
    gates = {
        "middle": write["middleError"] < arms["own"]["middleError"],
        "end": write["endError"] < arms["own"]["endError"],
        "reference": write["hits"] >= arms["full"]["hits"],
        "direct": all(
            write["hits"] > arms[k]["hits"]
            for k in ("skip", "own", "virtual", "reverse")
        ),
    }
    return {
        "arms": arms,
        "gates": gates,
        "passed": all(gates.values()),
        "restored": True,
    }


def grade(folder, seal):
    p = folder / "block.json"
    raw = io.load(p, seal)
    if json.loads(p.read_text()) != {
        **configuration(),
        "raw": io.sha(p.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected configuration")
    scores = {
        n: score({k[len(n) + 1 :]: v for k, v in raw.items() if k.startswith(n + "_")})
        for n in DTYPES
    }
    return {
        "scores": scores,
        "passed": all(v["passed"] for v in scores.values()),
        "seal": seal,
    }


if __name__ == "__main__":
    cmd, folder, *args = sys.argv[1:]
    torch.set_num_threads(1)
    if cmd == "collect" and not args:
        collect(Path(folder))
    elif cmd == "grade" and len(args) == 1:
        print(json.dumps(grade(Path(folder), *args), sort_keys=True, allow_nan=False))
    else:
        raise ValueError("Expected collect or grade")
