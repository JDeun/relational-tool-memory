"""Blind toy pullback study. Training, holdout decisions, and diagnostics are separate."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_cut_rule as rule
import rtm_repair_memodaydory_cut_run as base
import torch
from rtm_repair_memodaydory_pullback_fit import diagnostics, directions
from rtm_repair_memodaydory_pullback_grad import jacobian
from rtm_repair_memodaydory_site_fit import fit

REG = "5e5318162cb853ee6845bbbd6868259900ca529b"
TRAIN = tuple(range(986501, 986509))
TEST = tuple(range(986601, 986609))
PLANS = ((5, 20), (20, 34), (34, 42))
ARMS = (
    "answer",
    "signed",
    "energy",
    "reverse",
    "delete",
    "restore",
    "base",
    "projected",
    "tangent",
    "slope",
    "fit0",
    "fit1",
    "fit2",
)
DIRECT = ARMS[6:]
FULL = ("base", "answer", "signed", "energy", "reverse")
STAGES = ("learn", "read", "grad")
TOL = base.TOL
SITE = base.SITES
THRESHOLD = base.THRESHOLD


def metadata(parents):
    return {
        "registration": REG,
        "train": list(TRAIN),
        "test": list(TEST),
        "plans": list(map(list, PLANS)),
        "arms": list(ARMS),
        "threshold": THRESHOLD,
        "precision": TOL,
        "threads": 1,
        "chunk": 2,
        "loops": 1,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "parents": list(parents),
        "stage": STAGES[len(parents)],
    }


def verify(folder, seals):
    if len(seals) > 3:
        raise ValueError("Unexpected seals")
    for i, seal in enumerate(seals):
        path = folder / (STAGES[i] + ".json")
        if io.sha(path) != seal or json.loads(path.read_text()) != {
            **metadata(seals[:i]),
            "raw": io.sha(path.with_suffix(".npz")),
        }:
            raise ValueError("Study changed")


def gradients(cfg, w, batches, plan, b):
    return tuple(
        map(
            np.stack,
            zip(*(jacobian(cfg, w, *x, *plan, b) for x in batches), strict=True),
        )
    )


def observe(model, x, plan, head, v):
    w, r, _ = head

    def write(j, h):
        if j != plan[0]:
            return None
        a = rule.amplitude(h.numpy(), w, r)
        return torch.tensor(a[:, None] * v, dtype=h.dtype)

    end, states = model.sites(*x, plan, None if v is None else write)
    return {
        "h": states[plan[0]].numpy(),
        "g": states[plan[1]].numpy(),
        "end": end.numpy(),
    }


def learn(dtype, seeds=TRAIN):
    cfg, w, batches = base.examples(dtype, seeds)
    model = base.Sites(cfg, w, chunk=2)
    y = np.stack([base.answer(*x) for x in batches])
    refs = [model.sites(*x, SITE) for x in batches]
    h = np.stack([torch.stack(list(t.values())).numpy() for _, t in refs])
    end = np.stack([m.numpy() for m, _ in refs])
    heads = [fit(h[:, i], y) for i in range(len(SITE))]
    ws, rs = map(np.stack, zip(*heads, strict=True))
    data = {"answer": ws, "relation": rs, "states": h, "labels": y, "end": end}
    for p, plan in enumerate(PLANS):
        j, k = map(SITE.index, plan)
        head = base.heads(data, plan)
        first, late, J = gradients(cfg, w, batches, plan, head[2])
        a = np.stack([rule.amplitude(u, *head[:2]) for u in h[:, j]])
        s = np.stack([rule.score(u, head[2]) for u in h[:, k]])
        vs = np.stack(directions(a, J, head[0]))
        learned = diagnostics(a, J, vs[1], s)["slope"]
        placed = []
        coeff = []
        for v in vs:
            trial = base.stack([observe(model, x, plan, head, v) for x in batches])
            q = np.stack([rule.score(u, head[2]) for u in trial["g"]])
            coeff.append(
                [base.slope(a, q - s), base.slope(a, trial["end"].astype(float) - end)]
            )
            placed.append(trial)
        values = {
            "first": first,
            "late": late,
            "J": J,
            "a": a,
            "v": vs,
            "slope": np.array(learned),
            "coefs": np.array(coeff),
            **base.stack(placed),
        }
        for tag, arr in values.items():
            data[f"p{p}_{tag}"] = arr
    return data


def write_vector(vs, arm):
    if arm in ("restore", "signed"):
        return vs[1]
    if arm == "reverse":
        return -vs[1]
    if arm in ("answer", "energy"):
        return vs[ARMS.index(arm)]
    if arm == "delete" or arm in DIRECT:
        return None
    raise ValueError("Unknown intervention")


def selective(model, x, plan, head, vs, slope, coefs, arm):
    model.calls = []
    w, r, b = head
    v = write_vector(vs, arm)
    data = {}

    def write(j, h):
        if j != plan[0] or data:
            raise ValueError("Source order")
        data["h"] = h.numpy()
        a = rule.amplitude(data["h"], w, r)
        data["amp"] = a
        if v is not None:
            return torch.tensor(a[:, None] * v, dtype=h.dtype)
        return None

    def select(j, g):
        if j != plan[1] or "g" in data:
            raise ValueError("Decision order")
        z = data["g"] = g.numpy()
        a = data["amp"]
        if arm == "projected":
            q = rule.projected(z, b, a, vs[1])
        elif arm == "tangent":
            q = rule.tangent(z, b, a, vs[1])
        else:
            q = rule.score(z, b)
            if arm == "slope":
                q = q + slope * a
            if arm.startswith("fit"):
                q = q + coefs[int(arm[-1]), 0] * a
        data["score"] = q
        return torch.from_numpy(abs(q) < THRESHOLD)

    keep, tail = model.cut(*x, *plan, write, select)
    rows = keep.numpy()
    if (np.diff(rows) <= 0).any():
        raise ValueError("Reordered suffix")
    calls = np.zeros(52, np.int64)
    for i, (j, count) in enumerate(model.calls):
        if i != j or count < 1:
            raise ArithmeticError("Layer mismatch")
        calls[i] = count
    raw = np.zeros(8, dtype=np.float64)
    raw[rows] = tail.numpy()
    final = data["score"].copy()
    final[rows] = raw[rows]
    if arm.startswith("fit"):
        final[rows] += coefs[int(arm[-1]), 1] * data["amp"][rows]
    data.update(tail=raw, final=final, keep=np.isin(np.arange(8), rows), calls=calls)
    return data


def read(dtype, t, seeds=TEST):
    cfg, w, batches = base.examples(dtype, seeds)
    ref = base.Sites(cfg, w, chunk=2)
    model = base.Observed(cfg, w, chunk=2)
    data = {"width": np.array([x[0].shape[1] for x in batches], np.int64)}
    for p, plan in enumerate(PLANS):
        params = base.group(t, f"p{p}")
        vs = params["v"]
        head = base.heads(t, plan)
        whole = []
        cut = []
        for x in batches:
            whole.append(
                base.stack(
                    [observe(ref, x, plan, head, write_vector(vs, arm)) for arm in FULL]
                )
            )
            cut.append(
                base.stack(
                    [
                        selective(
                            model,
                            x,
                            plan,
                            head,
                            vs,
                            params["slope"],
                            params["coefs"],
                            arm,
                        )
                        for arm in ARMS
                    ]
                )
            )
        for field, items in (("full", whole), ("cut", cut)):
            for tag, value in base.stack(items).items():
                data[f"p{p}_{field}_{tag}"] = value
    return data


def diagnose(dtype, t, seeds=TEST):
    cfg, w, batches = base.examples(dtype, seeds)
    out = {}
    for p, plan in enumerate(PLANS):
        vals = gradients(cfg, w, batches, plan, base.heads(t, plan)[2])
        for name, x in zip(("first", "late", "J"), vals, strict=True):
            out[f"p{p}_{name}"] = x
    return out


def collect(folder, seals):
    if len(seals) >= 3:
        raise ValueError("Only three stages")
    verify(folder, seals)
    name = STAGES[len(seals)]
    if not seals:
        folder.mkdir()
    else:
        t = io.load(folder / "learn.json", seals[0])
    path = folder / (name + ".json")
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    arrays = {}
    with patch.object(core, "YN", (1, 2)):
        for prec in TOL:
            dtype = getattr(torch, prec)
            if not seals:
                out = learn(dtype)
            else:
                fn = read if len(seals) == 1 else diagnose
                out = fn(dtype, base.group(t, prec))
            arrays.update({prec + "_" + key: v for key, v in out.items()})
    io.save(path, metadata(seals), arrays)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2:])
