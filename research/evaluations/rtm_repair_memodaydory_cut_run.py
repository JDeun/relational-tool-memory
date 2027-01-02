"""Train on eight artificial bundles; collect new unlabelled selective and full runs."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_cut_rule as rule
import torch
from rtm_repair_memodaydory_cut_model import Cut
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_site_fit import fit
from rtm_repair_memodaydory_site_model import Sites

REG = "501837ee49001718737c75ef28231560969a8894"
TRAIN = tuple(range(986301, 986309))
EVAL = tuple(range(986401, 986409))
SITES = (5, 20, 34, 42)
PLANS = ((5, 20), (20, 34), (34, 42), (5, 42))
ARMS = ("write", "base", "projected", "tangent", "fit", "reverse", "delete", "restore")
TOL = {"float32": 2e-5, "float64": 1e-12}
THRESHOLD = 0.25


def meta(parent=None):
    return {
        "registration": REG,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "training": list(TRAIN),
        "evaluation": list(EVAL),
        "sites": list(SITES),
        "plans": list(map(list, PLANS)),
        "arms": list(ARMS),
        "tolerance": TOL,
        "threshold": THRESHOLD,
        "threads": 1,
        "chunk": 2,
        "repeat": 1,
        "stage": "training" if parent is None else "evaluation",
        "parent": parent,
    }


def examples(dtype, seeds):
    cfg, w, *_ = fixture(dtype, seeds[0])
    return cfg, w, [fixture(dtype, s)[2:4] for s in seeds]


def answer(ids, loc):
    return ids[torch.arange(8), loc[:, 0]].numpy() % 2 == 1


def slope(a, shift):
    x = a.ravel()
    den = x @ x
    return float(x @ shift.ravel() / den) if den else 0.0


def stack(records):
    return {k: np.stack([x[k] for x in records]) for k in records[0]}


def dense(net, x, plan, head, sign):
    first, last = plan
    w, r, _ = head

    def write(j, h):
        if j == first:
            a = rule.amplitude(h.numpy(), w, r)
            return torch.tensor(sign * a[:, None] * rule.unit(w), dtype=h.dtype)
        return None

    margin, trace = net.sites(*x, plan, write if sign else None)
    return {"h": trace[first].numpy(), "g": trace[last].numpy(), "end": margin.numpy()}


def heads(data, plan):
    j, k = map(SITES.index, plan)
    return data["answer"][j], data["relation"][j], data["answer"][k]


def train(dtype, seeds=TRAIN):
    cfg, w, batches = examples(dtype, seeds)
    ref = Sites(cfg, w, chunk=2)
    y = np.stack([answer(*x) for x in batches])
    base = [ref.sites(*x, SITES) for x in batches]
    h = np.stack([torch.stack(list(t.values())).numpy() for _, t in base])
    end = np.stack([m.numpy() for m, _ in base])
    fits = [fit(h[:, k], y) for k in range(len(SITES))]
    ws, rs = map(np.stack, zip(*fits, strict=True))
    data = {"states": h, "end": end, "labels": y, "answer": ws, "relation": rs}
    for p, plan in enumerate(PLANS):
        head = heads(data, plan)
        moved = stack([dense(ref, x, plan, head, 1) for x in batches])
        j, k = map(SITES.index, plan)
        a = np.stack([rule.amplitude(u, *head[:2]) for u in h[:, j]])
        diff = np.stack(
            [
                rule.score(g, head[2]) - rule.score(u, head[2])
                for g, u in zip(moved["g"], h[:, k], strict=True)
            ]
        )
        data[f"slopes{p}"] = np.array(
            [slope(a, diff), slope(a, moved["end"].astype(float) - end)]
        )
        data[f"moved{p}"] = moved["g"]
        data[f"tail{p}"] = moved["end"]
    return data


class Observed(Cut):
    def layer(self, x, j, cond=None):
        self.calls.append((j, len(x)))
        return super().layer(x, j, cond)


def selective(net, x, plan, head, slopes, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    net.calls = []
    data = {}
    w, r, b = head
    v = rule.unit(w)
    direction = {"write": 1, "reverse": -1, "restore": 1}.get(arm, 0)

    def write(j, h):
        if j != plan[0] or data:
            raise RuntimeError("Unexpected source")
        data["h"] = h.numpy()
        a = rule.amplitude(data["h"], w, r)
        data["amp"] = a
        return (
            torch.tensor(direction * a[:, None] * v, dtype=h.dtype)
            if direction
            else None
        )

    def select(j, g):
        if j != plan[1] or "g" in data:
            raise RuntimeError("Unexpected readout")
        data["g"] = g.numpy()
        z = data["g"]
        if arm == "projected":
            q = rule.projected(z, b, data["amp"], v)
        elif arm == "tangent":
            q = rule.tangent(z, b, data["amp"], v)
        else:
            q = rule.score(z, b)
            if arm == "fit":
                q = q + slopes[0] * data["amp"]
        data["score"] = q
        return torch.from_numpy(abs(q) < THRESHOLD)

    keep, margin = net.cut(*x, *plan, write, select)
    calls = np.zeros(52, dtype=np.int64)
    for index, (layer, count) in enumerate(net.calls):
        if index != layer or count < 1:
            raise RuntimeError("Invalid call sequence")
        calls[layer] = count
    tail = np.zeros(8, dtype=np.float64)
    rows = keep.numpy()
    tail[rows] = margin.numpy()
    final = data["score"].copy()
    final[rows] = tail[rows]
    if arm == "fit":
        final[rows] += data["amp"][rows] * slopes[1]
    data.update(calls=calls, tail=tail, final=final, keep=np.isin(np.arange(8), rows))
    return data


def evaluate(dtype, data, seeds=EVAL):
    cfg, w, batches = examples(dtype, seeds)
    ref = Sites(cfg, w, chunk=2)
    model = Observed(cfg, w, chunk=2)
    out = {"width": np.array([x[0].shape[1] for x in batches], np.int64)}
    for p, plan in enumerate(PLANS):
        head = heads(data, plan)
        slopes = data[f"slopes{p}"]
        full = stack(
            [
                stack([dense(ref, x, plan, head, sign) for sign in (0, 1, -1)])
                for x in batches
            ]
        )
        paths = stack(
            [
                stack([selective(model, x, plan, head, slopes, arm) for arm in ARMS])
                for x in batches
            ]
        )
        for label, fields in (("full", full), ("cut", paths)):
            for k, value in fields.items():
                out[f"{p}_{label}_{k}"] = value
    return out


def load(folder, seal, parent=None):
    name = "train" if parent is None else "cuts"
    path = folder / (name + ".json")
    x = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **meta(parent),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected metadata")
    return x


def group(data, name):
    prefix = name + "_"
    return {k.removeprefix(prefix): v for k, v in data.items() if k.startswith(prefix)}


def collect(folder, seal=None):
    if seal is None:
        folder.mkdir()
        stem = "train"
    else:
        training = load(folder, seal)
        stem = "cuts"
    if any((folder / (stem + ext)).exists() for ext in (".json", ".npz")):
        raise FileExistsError(stem)
    out = {}
    torch.set_num_threads(1)
    with patch.object(core, "YN", (1, 2)):
        for name in TOL:
            dtype = getattr(torch, name)
            results = (
                train(dtype) if seal is None else evaluate(dtype, group(training, name))
            )
            out.update({name + "_" + k: v for k, v in results.items()})
    io.save(folder / (stem + ".json"), meta(seal), out)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), *sys.argv[2:])
