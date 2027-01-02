"""Run the early ladder and direct controls over a sealed support-only archive."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_ladder_collect as capture
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_ladder_archive import TRAIN, passive
from rtm_repair_memodaydory_ladder_model import SITES, Ladder
from rtm_repair_memodaydory_ladder_read import read
from rtm_repair_memodaydory_ladder_route import route
from rtm_repair_memodaydory_probe_pass import prepare

RULES = "38999e905589e89873387e9554dcb1694d59ed66"
HEADS = "757e3077f202271d93ef41cd1b25b7632da399158f6aae2b4af5f358932caad1"
FOLDER = "ladder-f86cbe711"
DIRECT = ("score", "single", "near", "ridge", "frequency", "majority")
VARIANTS = (
    "positive",
    "first",
    "second",
    "erase",
    "reverse",
    "fixed",
    "bad",
    "restored",
)
ARMS = (
    *VARIANTS,
    *(f"read{j}" for j in SITES),
    "virtual",
    "tangent",
    "folded",
    "memory1",
    "memory2",
    "mean",
    *DIRECT,
    "yes",
    "no",
)
CONTROLS = tuple(k for k in ARMS if k not in ("positive", "bad", "restored"))


def expected():
    return {
        "registration": capture.REG,
        "rules": RULES,
        "train": TRAIN,
        "heads": HEADS,
        "arms": list(ARMS),
        "controls": list(CONTROLS),
        "questions": capture.QUESTIONS,
        "checkpoint": capture.core.REV,
        "source": 5,
        "exit": 13,
        "skip": list(range(7, 13)),
        "cpu": True,
        "dtype": "float32",
        "threads": 6,
        "loops": 1,
        "chunk": 2,
        "trainingOnly": True,
        "timedComparison": False,
    }


def split(params, t):
    def block(prefix):
        return {
            k[len(prefix) :]: torch.from_numpy(np.ascontiguousarray(v[t]))
            if v[t].ndim
            else torch.as_tensor(v[t])
            for k, v in params.items()
            if k.startswith(prefix)
        }

    return tuple(block(a + "_") for a in ("w", "active", "edited", "restored"))


def evaluate(scores, output, passive, weights, prior, scalars):
    def classify(h, w):
        return F.normalize(h.double(), dim=1, eps=1e-30) @ w

    for j, v, h in zip(SITES, weights["read"], passive, strict=True):
        scores[f"read{j}"] = classify(h, v)
    w = weights["read"][-1]
    for key, item in output.items():
        scores[key] = classify(item["after13"], w)
    main = output["positive"]
    scores["virtual"] = classify(
        output["first"]["after13"].double() + main["d2"].double(), w
    )
    scores["memory1"] = main["v1"].double()
    scores["memory2"] = main["v2"].double()
    scores["mean"] = (scores["memory1"] + scores["memory2"]) / 2
    for k in DIRECT:
        scores[k] = prior[k][:, None, :].expand(-1, 2, -1).reshape(24)
    scores["yes"] = torch.ones_like(scores["positive"])
    scores["no"] = -scores["yes"]
    scores.update(scalars)
    if set(scores) != set(ARMS):
        raise ArithmeticError("Missing comparator")
    return torch.stack([scores[k] for k in ARMS])


@torch.no_grad()
def run(net, states, early, params):
    weights, prior, edited, restored = params
    if not all(torch.equal(v, restored[k]) for k, v in prior.items()):
        raise ValueError("Incorrect revision")
    x = states[0]
    history = states[[0, 3]]

    def branch(**opts):
        return route(net, x, history, weights, prior, **opts)

    full = branch()
    zero = branch(first=0, second=0)
    outputs = {
        "positive": full,
        "first": branch(second=0),
        "second": branch(first=0),
        "erase": zero,
        "reverse": branch(first=-1, second=-1),
        "fixed": branch(fixed=zero["bridge"]),
        "bad": route(net, x, history, weights, edited),
        "restored": route(net, x, history, weights, restored),
    }
    deployed = route(net, early, history, weights, prior)
    scalars = read(net, full["bridge"], full["d2"], weights["read"][-1])
    scores = evaluate({}, outputs, states, weights, prior, scalars)
    record = {
        "scores": scores,
        "bits": scores > 0,
        "rawScore": full["after13"].double() @ weights["read"][-1],
        "early": early,
    }
    for key, item in {**outputs, "deploy": deployed}.items():
        for name in ("p1", "p2", "after13", "write5", "after6", "bridge", "write12"):
            record[key + "_" + name] = item[name]
    if not all(torch.isfinite(v).all() for v in record.values()):
        raise ArithmeticError("Nonfinite result")
    return {k: v.numpy() for k, v in record.items()}


def discrete(bits, seal):
    return {"meta": expected(), "digest": seal, "bits": bits.tolist()}


def collect(path, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(dest.iterdir()):
        raise RuntimeError("CPU only and empty output required")
    torch.set_num_threads(1)
    file = dest.parent / "heads.npz"
    if io.sha(file) != HEADS:
        raise ValueError("Training parameter mismatch")
    with np.load(file, allow_pickle=False) as f:
        params = dict(f)
    data, lengths = passive(dest.parent.parent / FOLDER / "out")
    texts = capture.text_only(dest.parent / "questions.npz")
    panels = [prepare(path, t) for t in texts]
    print("verified support", capture.REG, flush=True)
    net = Ladder.load(path, chunk=2)
    torch.set_num_threads(6)
    stop = []
    for i, panel in enumerate(panels):
        for b, (ids, loc) in enumerate(panel):
            if not np.array_equal(loc[:, 0].numpy() + 1, lengths[i, b]):
                raise ValueError("Length mismatch")
            stop.append(net.early(ids, loc))
            print("completed batch", i, b, flush=True)
    act = torch.cat(stop).reshape(8, 24, -1)
    states = torch.from_numpy(data).reshape(5, 8, 24, -1)
    results = []
    for t in range(8):
        results.append(run(net, states[:, t], act[t], split(params, t)))
        print("verified fold", t, flush=True)
    raw = {k: np.stack([r[k] for r in results]) for k in results[0]}
    file = dest / "trace.json"
    io.save(file, {**expected(), "torch": str(torch.__version__)}, raw)
    with (dest / "decisions.json").open("x") as f:
        json.dump(
            discrete(raw["bits"], io.sha(file)), f, sort_keys=True, allow_nan=False
        )
        f.write("\n")


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
