"""R5609. Test unknown-source reliability at unseen history lengths."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_reliability_input as source
import rtm_carry_online_budget_confirmation_reliability_read as run
import rtm_carry_online_budget_confirmation_validity as old
import torch

from research.runtime import rtm_validity_svd as ridge
from research.runtime.rtm_reliability_metrics import metrics
from research.runtime.rtm_wide_interaction import controls

REG = source.REG
READS = {
    "qwen": "0a6e40d1e11120e987c4e1e63085999cee4e3c575123aaba5fa8142acd099c8e",
    "gemma": "3f35cbf9b6300ebf834e056f4762b4600759c777431d5d5fa0087fdd1779162c",
}
DEST = source.ROOT / "rtm-autoresearch-5609-confirmation-reliability.json"
RAW = DEST.with_suffix(".npz")
PENALTY = 1e-8
NAMES = (*run.read.KINDS, "raw", "outer", "direct", "noCount", "noSwitch")
ARMS = (*NAMES, "off", "maskCount", "maskSwitch")
LAWS = tuple(source.ref.LAWS)
D, N, K = np.array(source.KEYS).T
TRAIN = np.isin(N, source.TRAIN)
BASE_COUNT = np.array([source.KEYS.index((d, 0, 0)) for d in D])
BASE_SWITCH = np.array(
    [source.KEYS.index((0, n, k)) for n, k in zip(N, K, strict=True)]
)


def truth(parent):
    entries = [parent[LAWS[d]][str(n)]["counts"][k]["rows"] for d, n, k in source.KEYS]
    mass = np.array([[r["mass"] for r in row] for row in entries])
    labels = np.array([[r["labelMass"] for r in row] for row in entries])
    target = np.array([[r["target"] for r in row] for row in entries])
    np.testing.assert_allclose(labels.sum(-1), mass, rtol=0, atol=1e-12)
    np.testing.assert_allclose(labels[..., 1] / mass, target, rtol=0, atol=1e-12)
    return mass, target


def direct(x):
    # Build a learned 15-column control using only the same two records.
    e = 4 * x[..., 0, 4:7].sum(-1) - 2
    a = x[..., 1, :]
    r = e * a[..., 1]
    z = e * a[..., 2]
    j, k, f, d = (a[..., i] for i in (3, 4, 5, 6))
    g = np.stack((np.ones_like(j), k, f, d, d * k, d * f, (k - f) ** 2), -1)
    return np.concatenate(
        (
            (r * (1 - j))[..., None],
            (0.5 * (j * r + z))[..., None] * g,
            (0.5 * (j * r - z))[..., None] * g,
        ),
        -1,
    )


def grid(x):
    return x.reshape(3, run.N, 4, 8, -1)


def trials(name):
    import rtm_carry_online_adapter as model

    spec = run.Reliability(name)
    rows, ws, weights, _, _ = spec.inputs(source.DEST)
    p = source.ROOT / f"{spec.tag}.json"
    assert run.read.sha(p) == READS[name]
    meta = json.loads(p.read_text())
    assert meta["revision"] == old.cross.REV[name] and meta["weights"] == weights
    assert (
        meta["source"] == run.LOCK
        and meta["registration"] == REG
        and meta["backbone"] == name
    )
    assert meta["run"] == spec.run_id and meta["rows"] == 3 * run.ROWS
    assert meta["ordinary"] == [6, 0] and meta["kinds"] == list(run.read.KINDS)
    scale = np.asarray(meta["scale"])
    np.testing.assert_allclose(scale, spec.scales, atol=1e-12, rtol=1e-12)
    assert len(meta["errors"]) == len(meta["digests"]) == 5
    for err in meta["errors"]:
        assert {"corruption", "restoration", "repeat", "future"} <= err.keys()
        assert max(err.values()) < 1e-8 and err["maxOff"] < 1e-10
        if name == "gemma":
            assert max(scale[:3]) * err["maxOff"] < 1e-10
            assert (
                max(scale[j] * err[n] for j, n in enumerate(run.read.KINDS[:3])) < 1e-8
            )
    mass, proj = [
        torch.tensor(meta[k], dtype=torch.float64) for k in ("mass", "projected")
    ]
    raw = rows.numpy()
    extra = [
        grid(raw),
        grid(raw[:, :, 0, :, None] * raw[:, :, 1, None, :]),
        grid(direct(raw)),
    ]
    for i, w in enumerate(ws):
        path = source.ROOT / f"{spec.tag}-{i}.npz"
        assert run.read.sha(path) == meta["digests"][i]
        with np.load(path) as f:
            assert (
                int(f["run"]) == spec.run_id and str(f["revision"]) == meta["revision"]
            )
            assert int(f["seedIndex"]) == i and str(f["weights"]) == weights[i]
            assert str(f["registration"]) == REG and str(f["source"]) == run.LOCK
            hidden, pre = f["reads"]
        z = model.write(rows.reshape(-1, 2, 8), w)
        project, coeff, plain = [grid(y.numpy()) for y in controls(z, mass, proj)]
        if name == "qwen":
            np.testing.assert_allclose(grid(pre), project, atol=1e-12, rtol=1e-12)
        h = grid(hidden)
        yield [h, grid(pre), coeff, plain, *extra, h[:, BASE_COUNT], h[:, BASE_SWITCH]]


def train(x, mass, target):
    # Moments use only observed histories in the training fold. For the initial
    # write the two otherwise identical Q rows marginalize the unavailable Q.
    if x.shape[:4] != (3, run.N, 4, 8):
        raise ValueError("Invalid feature grid")
    design = x[:, TRAIN, :2]
    weight = np.broadcast_to(mass[None, TRAIN, None, :], design.shape[:-1])
    y = np.broadcast_to(target[None, TRAIN, None, :], weight.shape)
    w = weight.ravel() / (3 * len(source.TRAIN) * len(LAWS) * 2)
    return next(ridge.fit(design.reshape(-1, x.shape[-1]), w, y.ravel(), [PENALTY]))


def fit(views, mass, target):
    heads = {}
    values = []
    for n, x in zip(NAMES, views, strict=True):
        h = train(x, mass, target)
        heads[n] = h
        values.append(ridge.predict(x, h))
    values.append(
        np.full_like(
            values[0], ridge.predict(np.zeros(views[0].shape[-1]), heads["hidden"])
        )
    )
    values.extend([values[0][:, idx] for idx in (BASE_COUNT, BASE_SWITCH)])
    return heads, np.stack(values)


def judge(scores, baseline):
    full = scores["hidden"]
    post = full["brier"][1]
    brier = post < min(
        full["brier"][0],
        baseline["unknown"],
        scores["noCount"]["brier"][1],
        scores["off"]["brier"][1],
    )
    transitions = all(
        not case[k] for case in full["conflicts"].values() for k in ("missed", "false")
    )
    comparisons = {
        n: post < scores[n]["brier"][1]
        for n in ("direct", "outer", "preMLP", "coefficients")
    }
    return {
        "history": brier,
        "transition": transitions,
        "betterThan": comparisons,
        "pass": brier and transitions and all(comparisons.values()),
    }


def evaluate(pred, mass, target, parent):
    cells = []
    for d, law in enumerate(LAWS):
        for n in source.TEST:
            match = np.flatnonzero((D == d) & (N == n))
            np.testing.assert_array_equal(K[match], np.arange(n + 1))
            ref = parent[law][str(n)]
            scores = {}
            for name, p in zip(ARMS, pred, strict=True):
                results = metrics(
                    p[:, :, match], mass[match], target[match], source.BITS
                )
                assert results["decompositionError"] < 1e-12
                np.testing.assert_allclose(
                    results["irreducible"],
                    [ref["risk"]["first"], ref["risk"]["bayes"]],
                    atol=1e-12,
                    rtol=0,
                )
                first = ref["minFlip"]["bayes"]
                required = list(range(first, n + 1)) if first is not None else []
                for case in results["conflicts"].values():
                    assert case["required"] == required
                scores[name] = results
            cells.append(
                {
                    "law": law,
                    "n": n,
                    "reference": ref["risk"],
                    "scores": scores,
                    **judge(scores, ref["risk"]),
                }
            )
    return {
        "cells": cells,
        **{k: all(c[k] for c in cells) for k in ("history", "transition", "pass")},
    }


@torch.no_grad()
def report():
    assert (
        run.read.sha(source.ref.DEST) == source.LOCK
        and run.read.sha(source.DEST) == run.LOCK
    )
    parent = json.loads(source.ref.DEST.read_text())
    mass, target = truth(parent)
    out = {
        "run": 5609,
        "registration": REG,
        "source": run.LOCK,
        "reference": source.LOCK,
        "reads": READS,
        "penalty": PENALTY,
        "arms": ARMS,
        "train": source.TRAIN,
        "test": source.TEST,
        "axes": {
            "brier": "initial added",
            "conflict": "match count x initial or added",
            "raw": "arm writer rotation key stage observation",
        },
    }
    forecasts = {}
    for name in READS:
        heads, pred = zip(*(fit(x, mass, target) for x in trials(name)), strict=True)
        pred = np.stack(pred, axis=1)
        assert pred.shape == (len(ARMS), 5, 3, run.N, 4, 8)
        forecasts[name] = pred
        out[name] = {"heads": list(heads), **evaluate(pred, mass, target, parent)}
    out["pass"] = all(out[n]["pass"] for n in READS)
    out["raw"] = run.read.write_arrays(
        RAW,
        run=5609,
        registration=REG,
        arms=ARMS,
        keys=source.KEYS,
        bits=source.BITS,
        **forecasts,
    )
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    doc = report()
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as f:
            f.write(data)
    assert DEST.read_text() == data
    print(run.read.sha(DEST))
    print("pass", doc["pass"])
