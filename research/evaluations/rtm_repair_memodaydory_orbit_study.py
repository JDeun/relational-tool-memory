"""Verify the complete frozen chain, before attaching the new outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_orbit_pass as worker
import rtm_repair_memodaydory_orbit_train as train
from rtm_repair_memodaydory_shift_limit import ceilings
from rtm_repair_memodaydory_shift_metrics import score
from rtm_repair_memodaydory_shift_recheck import evaluate, plan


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
        "noWrite": ~selected,
        "eligible": selected,
        "write": changed,
        "weaken": selected & ~data["strong"],
        "fullWeight": selected & data["strong"],
        "clipped": (data["radius"] > 0.05) & selected,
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


def restore(folder, seal):
    raw = io.load(folder / "pass.json", seal)
    cfg = json.loads((folder / "pass.json").read_text())
    require(
        cfg.pop("torch")
        and cfg == {**worker.expected(), "raw": io.sha(folder / "pass.npz")},
        "inference config",
    )
    panel, heads = maps(folder)
    h, _, y, _ = train.prior(folder.parent)
    for key, ref in train.fit(h, y).items():
        same(heads[key], ref, "training " + key)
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
            "linear",
            "h17",
            "legacyDelta",
            *(f"h{j}" for j in worker.SITES),
        ):
            v = d[key]
            require(
                v.shape == (8, 3072) and v.dtype == np.float32 and np.isfinite(v).all(),
                key,
            )
        e = panel["e"][b]
        s = worker.signals(d["p"], d["h16"], e, heads)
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
            require(not step[~m].any(), "write on an inactive row")
            require(
                np.all(
                    np.linalg.norm(step.astype(float), axis=1)
                    <= 0.05000001 * np.linalg.norm(d["h16"].astype(float), axis=1)
                ),
                "radius",
            )
        require(not d["linearDelta"][~d["selected"]].any(), "active linear control")
        w = heads["read"][0]
        require(
            np.max(abs(d["orthogonal"].astype(float) @ w)) <= np.linalg.norm(w) * 1e-6,
            "orthogonality",
        )
        same(d["margin"], d["zeroMargin"], "legacy erase")
        same(
            d["positive"][~d["selected"]],
            d["erase"][~d["selected"]],
            "no-write mismatch",
        )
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
    same(arms["u"], arms["read16"], "instant read")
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
        "read16",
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
        "moved16": int(np.any(raw["h16"] + raw["delta"] != raw["h16"], axis=-1).sum()),
        "moved17": int(write_change.sum()),
        "skippedWrites": int((~selected).sum()),
        "writesByBatch": selected.sum(axis=1).tolist(),
        "singleEligible": int(raw["single_selected"].sum()),
        "wrongEligible": int(raw["bad_selected"].sum()),
        "wrongMoved": int((wrong != pos).sum()),
        "correctionGained": int(((pos == truth) & (wrong != truth)).sum()),
        "correctionLost": int(((pos != truth) & (wrong == truth)).sum()),
        "gainMatched": {k: int((fixed & (v == truth)).sum()) for k, v in arms.items()},
        "gainUnmatchedByListedScalars": int(
            (fixed & np.logical_and.reduce([arms[k] != truth for k in direct])).sum()
        ),
        "linearDifference": int((pos != arms["linear"]).sum()),
        "virtualDifference": int((pos != arms["virtual"]).sum()),
        "passive17MaxAbs": float(np.max(abs(raw["erase"] - raw["h17"]))),
        "earlyReadDifference": int((arms["read16"] != erase).sum()),
        "reapplied": int(
            (
                (pos == arms["reapply"])
                & np.all(raw["positive"] == raw["reapply"], axis=2)
            ).sum()
        ),
        "stepRows": int(np.any(raw["delta"] != 0, axis=2).sum()),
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
        "ceilings": {
            k: v
            for k, v in ceilings(
                layout, truth, arms, np.ones_like(truth), worker.CONTROLS
            ).items()
            if k != "fixed"
        },
        "allFour": int(
            np.logical_or.reduce(
                [arms[k] == truth for k in ("positive", "reverse", "erase", "linear")]
            ).sum()
        ),
        "recheck": {
            **evaluate(layout, policy, truth, arms),
            "counts": policy["counts"].tolist(),
            "pick": policy["pick"].tolist(),
        },
    }


if __name__ == "__main__":
    mode, folder, *args = sys.argv[1:]
    if mode == "audit" and len(args) == 2:
        report = audit(Path(folder), *args)
    else:
        raise ValueError("Expected audit and two commitments")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
