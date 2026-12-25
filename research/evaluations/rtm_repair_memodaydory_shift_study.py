"""Verify the complete frozen chain, before attaching the new outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_shift_pass as worker
import rtm_repair_memodaydory_shift_train as train
from rtm_repair_memodaydory_shift_limit import ceilings
from rtm_repair_memodaydory_shift_metrics import score
from rtm_repair_memodaydory_shift_recheck import evaluate, plan

TRAIN = "5dd887d13c0fd4612012b398f8a25cb9dd2772051fa4b78d2a71fa37c9f2f44b"


def require(x, title):
    if not x:
        raise ValueError(title)


def same(x, y, title, close=False):
    require(x.shape == y.shape and x.dtype == y.dtype and np.isfinite(x).all(), title)
    if close:
        np.testing.assert_allclose(x, y, rtol=3e-6, atol=2e-8, err_msg=title)
    else:
        require(x.tobytes() == y.tobytes(), title)


def maps(folder):
    heads = {}
    for name, digest in (("heads", worker.PARAMS), ("questions", worker.QUESTIONS)):
        p = folder / (name + ".npz")
        require(io.sha(p) == digest, name)
        with np.load(p, allow_pickle=False) as f:
            heads[name] = dict(f)
    return heads["questions"], heads["heads"]


def diagnosis(data, truth, prior, arms):
    # For setting 1 the learned d is (y1-y0)/2 on {-1,+1}.
    # In Boolean coding this is exactly the true signed effect.
    a = data["a"][:, ::2] > 0.5
    d = data["d"][:, 1::2]
    effect = truth[:, 1::2].astype(int) - truth[:, ::2]
    guessing = np.where(a, np.sign(d), 0)
    old = prior[:, 1::2].astype(int) - prior[:, ::2]
    nonzero = effect != 0
    selected = data["selected"]
    changed = np.any(data["delta"] != 0, axis=2)
    kinds = {
        "decided": ~selected,
        "routed": selected,
        "write": changed,
        "weaken": selected & ~data["strong"],
        "fullWeight": selected & data["strong"],
        "clipped": abs(data["gain"]) == 0.05,
        "conflict": (data["g"] > 0) != (data["b"] > 0),
    }
    return {
        "magnitude": int((nonzero == a).sum()),
        "signed": int((guessing == effect).sum()),
        "directionHits": int((np.sign(d[nonzero]) == effect[nonzero]).sum()),
        "directionRows": int(nonzero.sum()),
        "stability": int(((old == guessing) == (old == effect)).sum()),
        "sameEffect": int((effect == old).sum()),
        "trueChanges": int((truth != prior).sum()),
        "priorContrast": int((old != 0).sum()),
        "magnitudePositive": int(a.sum()),
        "routing": {
            name: {
                "rows": int(mask.sum()),
                "hits": {
                    k: int((v[mask] == truth[mask]).sum()) for k, v in arms.items()
                },
            }
            for name, mask in kinds.items()
        },
    }


def training(folder):
    h, base, y, _ = train.prior(folder.parent)
    pred = io.load(folder / "training.json", TRAIN)
    fresh = train.predict(h, y, base)
    require(pred.keys() == fresh.keys(), "training keys")
    for k, v in fresh.items():
        same(pred[k], v, "trained " + k)
    _, weights = maps(folder)
    for k, v in train.fit(h, y).items():
        same(weights[k], v, "full fit " + k)
    arms = {k[4:]: v for k, v in pred.items() if k.startswith("arm_")}
    history, truth = y[:, :8], y[:, 8:]
    results = score(
        np.arange(32).reshape(8, 4),
        history,
        truth,
        arms,
        "b",
        tuple(k for k in arms if k != "b"),
    )
    return {
        "training": TRAIN,
        "trainingOnly": True,
        "metrics": results,
        "diagnosis": diagnosis(pred, truth, history, arms),
    }


def restore(folder, seal):
    raw = io.load(folder / "pass.json", seal)
    cfg = json.loads((folder / "pass.json").read_text())
    require(
        cfg.pop("torch")
        and cfg == {**worker.expected(), "raw": io.sha(folder / "pass.npz")},
        "inference config",
    )
    panel, heads = maps(folder)
    rows = train.calls.load(folder / "history.json", train.HISTORY, False)
    for key, x in train.inputs(rows).items():
        require(np.array_equal(panel[key], x), "unmatched history or setting")
    require(
        raw["lengths"].shape == (8, 2, 8)
        and raw["lengths"].dtype == np.int64
        and raw["lengths"].min() > 0,
        "prompt lengths",
    )
    for b in range(8):
        d = {k: v[b] for k, v in raw.items()}
        for key in (
            "p",
            "positive",
            "corrected",
            "single",
            "erase",
            "reverse",
            "reapply",
            "plain",
            "legacyDelta",
            *(f"h{j}" for j in worker.SITES),
        ):
            v = d[key]
            require(
                v.shape == (8, 3072) and v.dtype == np.float32 and np.isfinite(v).all(),
                key,
            )
        e = panel["e"][b]
        s = worker.signals(d["p"], d["h25"], e, heads)
        for key, v in s.items():
            same(d[key], v, "signal " + key, v.dtype.kind == "f")
        for key, prefix in (
            ("positive", ""),
            ("reverse", ""),
            ("reapply", ""),
            ("erase", ""),
            ("single", "single_"),
            ("corrected", "bad_"),
        ):
            m = d[prefix + "selected"]
            step = d[prefix + "delta"]
            require(
                not d[key][~m].any() and not step[~m].any(), "nonzero on a retired row"
            )
            require(
                np.all(
                    np.linalg.norm(step.astype(float), axis=1)
                    <= 0.05000001 * np.linalg.norm(d["h25"].astype(float), axis=1)
                ),
                "radius",
            )
        same(d["margin"], d["zeroMargin"], "legacy erase")
        same(d["plain"], d["erase"], "selected erase")
        same(d["positive"], d["reapply"], "reapply state")
        old = {k[4:]: v for k, v in d.items() if k.startswith("old_")}
        fresh = worker.decide(d, e, s, heads, old)
        same(d["bits"], fresh, "arm decisions")
    policy = plan(panel["layout"], raw["g"], raw["b"], raw["a"])
    for k, v in policy.items():
        same(raw[k], v, "policy " + k)
    arms = dict(zip(worker.ARMS, np.moveaxis(raw["bits"], 1, 0), strict=True))
    same(arms["positive"], arms["reapply"], "reapply")
    same(arms["late"], arms["erase"], "selected bypass")
    same(arms["recent"], panel["e"] > 0, "prior")
    same(arms["u"], arms["read25"], "instant read")
    return raw, panel, policy, arms


def compare(arms, truth, raw):
    pos = arms["positive"]
    erase = arms["erase"]
    fixed = (pos == truth) & (erase != truth)
    lost = (pos != truth) & (erase == truth)
    direct = (
        "g",
        "b",
        "t",
        "target",
        "sum",
        "immediate",
        "virtual",
        "output",
        "rawOutput",
        "read25",
        "read31",
        "recent",
    )
    selected = raw["selected"]
    write_change = np.any(raw["positive"] != raw["erase"], axis=-1)
    wrong = arms["corrected"]
    return {
        "repaired": int(fixed.sum()),
        "lost": int(lost.sum()),
        "moved25": int(np.any(raw["h25"] + raw["delta"] != raw["h25"], axis=-1).sum()),
        "moved31": int(write_change.sum()),
        "adoptedCount": int((~selected).sum()),
        "routedByBatch": selected.sum(axis=1).tolist(),
        "singleRouted": int(raw["single_selected"].sum()),
        "wrongRouted": int(raw["bad_selected"].sum()),
        "wrongMoved": int((wrong != pos).sum()),
        "correctionGained": int(((pos == truth) & (wrong != truth)).sum()),
        "correctionLost": int(((pos != truth) & (wrong == truth)).sum()),
        "gainMatched": {k: int((fixed & (v == truth)).sum()) for k, v in arms.items()},
        "gainUnmatchedByListedScalars": int(
            (fixed & np.logical_and.reduce([arms[k] != truth for k in direct])).sum()
        ),
        "routingChange": int((arms["read31"] != erase).sum()),
        "narrowedMismatch": int(((arms["read31"] != erase) & selected).sum()),
        "reapplied": int(
            (
                (pos == arms["reapply"])
                & np.all(raw["positive"] == raw["reapply"], axis=2)
            ).sum()
        ),
        "stepRows": int((raw["gain"] != 0).sum()),
        "retainedStateRows": int((~selected).sum()),
        "withMemoryVsWithout": int((pos != arms["single"]).sum()),
    }


def audit(folder, seal, target):
    data, panel, policy, arms = restore(folder, seal)
    observed = train.calls.load(folder / "targets.json", target, True, policy["pick"])
    record = json.loads((folder / "targets.json").read_text())
    require(record["predictions"] == seal, "target arrived before forecasts")
    truth = train.physical(observed, 1)
    prior = panel["e"] > 0
    layout = panel["layout"]
    lengths = data["lengths"]
    return {
        "registration": worker.REG,
        "predictions": seal,
        "targets": target,
        "adoption": False,
        "timed": False,
        "calls": 16,
        "previous": 16,
        "tokens": lengths.sum(axis=(0, 2)).tolist(),
        "padded": (8 * lengths.max(axis=2).sum(axis=0)).tolist(),
        "metrics": score(layout, prior, truth, arms, "positive", worker.CONTROLS),
        "diagnosis": diagnosis(data, truth, prior, arms),
        "attribution": compare(arms, truth, data),
        "ceilings": ceilings(layout, truth, arms, data["selected"], worker.CONTROLS),
        "recheck": {
            **evaluate(layout, policy, truth, arms),
            "counts": policy["counts"].tolist(),
            "pick": policy["pick"].tolist(),
        },
    }


if __name__ == "__main__":
    mode, folder, *args = sys.argv[1:]
    if mode == "training" and not args:
        report = training(Path(folder))
    elif mode == "audit" and len(args) == 2:
        report = audit(Path(folder), *args)
    else:
        raise ValueError("Expected training or audit and two commitments")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
