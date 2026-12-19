"""R1621. Partition R1619 losses and test suppressing threshold-crossing outputs."""

import json
from itertools import product

import numpy as np
import rtm_carry_transition as trial
import torch

study, b = trial.study, trial.b
direct, paired = trial.previous.direct, trial.previous.paired
LOCK = "ded4944e64cfbec39899b924171d6bc09d06efdf959c34ebb461b8b8a8d69797"
OLD = "a4f4dd426bcdcbe0cf8b7ec37bf4f89206702d45b08ec86d53876ca907238cdf"


def load():
    assert b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["names"]) == trial.MODES and str(f["source"]) == trial.previous.LOCK
        )
        return f["temporary"], f["persistent"], f["gate"], f["masks"]


def decompose(delta, phase, t, gate, masks, ref):
    phases = direct.phases.phase_masks(phase)
    groups = {}
    for name in direct.phases.NAMES:
        block = phases[name]
        early = phases.get(name + "First4", np.zeros_like(block))
        for source, active in (("matched", t), ("unmatched", ~t)):
            mask = block & active[..., None]
            n = int(mask.sum())
            total = float(delta[mask].mean())
            if source == "matched":
                np.testing.assert_allclose(total, ref[name][source], atol=1e-12, rtol=0)
            parts = {}
            for time, route, cross in product(
                ("first", "later"), ("temporary", "persistent"), ("same", "cross")
            ):
                select = (
                    mask
                    & (early if time == "first" else ~early)
                    & (gate if route == "persistent" else ~gate)
                    & (masks[2] if cross == "cross" else ~masks[2])
                )
                parts[f"{time}_{route}_{cross}"] = {
                    "n": int(select.sum()),
                    "gain": float(delta[select].sum() / n),
                }
            assert sum(v["n"] for v in parts.values()) == n
            np.testing.assert_allclose(
                sum(v["gain"] for v in parts.values()), total, atol=1e-12, rtol=0
            )
            groups[name + "_" + source] = {"n": n, "total": total, "parts": parts}
    return groups


def report():
    temp, carry, gate, masks = load()
    path = trial.PATH.with_name("rtm-autoresearch-1619-dual.json")
    assert b.decoder.sha256_file(path) == OLD
    old = json.loads(path.read_bytes())["models"]
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    weights = paired.draws()
    np.testing.assert_array_equal(masks[1], masks[2] & ~gate)
    subsets = {
        "all": np.ones_like(gate),
        "faultMatched": (phase == 2) & t[..., None],
        "changeMatched": (phase == 1) & t[..., None],
        "stable": phase == 0,
        "returned": phase >= 3,
    }
    rows = {}
    for i, m in enumerate(study.split.MODELS):
        readers = dict(zip(trial.READERS, (i, 3, 4, 5), strict=True))
        preds = {}
        for j, mode in enumerate(trial.MODES):
            for a, c in product(readers, repeat=2):
                preds[f"{mode}_{a}_{c}"] = study.combine(
                    gate, temp[j, readers[a]], carry[j, readers[c]]
                )
            np.testing.assert_allclose(
                preds[mode + "_off_off"], base, atol=1e-12, rtol=0
            )
        panels = [old[m]["panels"][k] for k in direct.phases.IDS]
        extra = {
            k: np.array([p["brier"] + p["margins"][k] for p in panels])
            for k in sorted(set(panels[0]["margins"]) - {"best908"})
        }
        assert len(extra) == 332
        extra["r1619"] = np.array([p["brier"] for p in panels])
        prior = preds["original_internal_internal"]
        np.testing.assert_allclose(
            extra["r1619"], ((prior - y) ** 2).mean((1, 2)), atol=1e-12, rtol=0
        )
        p = preds.pop("rise_internal_internal")
        for k, v in preds.items():
            if not k.startswith("original_"):
                extra["cross_" + k] = ((v - y) ** 2).mean((1, 2))
        assert len(extra) == 364
        row = direct.compare(
            p, base, y, t, phase, novel, extra, original=x[..., 1].sum(-1)
        )
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        delta = (base - y) ** 2 - (prior - y) ** 2
        groups = decompose(delta, phase, t, gate, masks, old[m]["phases"])
        g = groups["inspectionFault_matched"]
        rise = g["parts"]["first_temporary_cross"]["gain"]
        early = rise + g["parts"]["first_temporary_same"]["gain"]
        refs = {
            "removed": base,
            "r1619": prior,
            "either": preds["either_internal_internal"],
            "noCarry": preds["rise_internal_off"],
            "noTemp": preds["rise_off_internal"],
        }
        stats = {}
        for mode, pred in (("rise", p), ("either", refs["either"])):
            loss = (pred - y) ** 2
            matched = {
                f"{a}_{c}": preds[f"{mode}_{a}_{c}"]
                for a, c in product(("linear", "bilinear"), repeat=2)
            }
            compare = refs if mode == "rise" else {"removed": base, "r1619": prior}
            stats[mode] = {
                k: {
                    s: paired.estimate((v - y) ** 2 - loss, weights, mask)
                    for s, mask in subsets.items()
                }
                for k, v in (matched | compare).items()
            }
        improvement = stats["rise"]["r1619"]
        tests = {
            "early": g["total"] < 0 and early <= g["total"] / 2,
            "rise": early < 0 and rise <= early / 2,
            "joint": all(improvement[k]["mean"] > 0 for k in ("all", "faultMatched")),
        }
        rows[m] = row | {
            "controls": len(extra),
            "partition": groups,
            "paired": stats,
            "predictions": tests,
        }
    return {
        "run": 1621,
        "forecasts": LOCK,
        "controls": OLD,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "predictionMet": all(
            all(rows[m]["predictions"].values()) for m in ("olmo-1b", "qwen-2b")
        ),
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
