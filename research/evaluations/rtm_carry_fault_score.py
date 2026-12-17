"""R1623. Test causal-direction gating against complementary and earlier outputs."""

import json
from itertools import product

import numpy as np
import rtm_carry_fault as trial
import torch

old = trial.previous
study, b, direct, paired = old.study, old.b, old.direct, old.paired
LOCK = "5e5c2521c3b0ab3e2f565597be1bc3726bc7b181cb72457cc5a47a7668a6e387"
SCORE = "113d12bc5933b0ccc965e9c0ce6b7894dafc0e73d8a64ca9f24059f74a580a3c"


def reference(filename, digest):
    path = trial.PATH.with_name("rtm-autoresearch-" + filename + ".json")
    assert b.decoder.sha256_file(path) == digest
    return json.loads(path.read_bytes())["models"]


def controls(row, key, count):
    panels = [row["panels"][k] for k in direct.phases.IDS]
    keys = set(panels[0]["margins"]) - {"best908"}
    assert len(keys) == count and key not in keys
    return {
        k: np.array([p["brier"] + p["margins"][k] for p in panels])
        for k in sorted(keys)
    } | {key: np.array([p["brier"] for p in panels])}


def routes(i, gate, instant, carry):
    readers = dict(zip(old.trial.READERS, (i, 3, 4, 5), strict=True))
    return {
        a + "_" + c: study.combine(gate, instant[readers[a]], carry[readers[c]])
        for a, c in product(readers, repeat=2)
    }


def load():
    assert b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == old.LOCK and tuple(f["names"]) == trial.MODES
        assert str(f["timing"]) == study.timing.trial.TRAIN
        return f["temporary"], f["masks"]


def evaluate(pred, controls, base, x, t, y, phase, novel):
    row = direct.compare(
        pred, base, y, t, phase, novel, controls, original=x[..., 1].sum(-1)
    )
    for panel in row["panels"].values():
        panel["best"] = min(panel["margins"], key=panel["margins"].get)
    return row | {"controls": len(controls)}


def stats(pred, refs, y, subsets, weights):
    loss = (pred - y) ** 2
    return {
        k: {
            s: paired.estimate((v - y) ** 2 - loss, weights, mask)
            for s, mask in subsets.items()
        }
        for k, v in refs.items()
    }


def subsets(phase, t):
    return {
        "all": np.ones_like(phase, bool),
        "faultMatched": (phase == 2) & t[..., None],
        "changeMatched": (phase == 1) & t[..., None],
        "stable": phase == 0,
        "returned": phase >= 3,
    }


def report():
    temp, parts = load()
    original, carry, gate, masks = old.load()
    np.testing.assert_array_equal(parts.sum(0), masks[1])
    previous = reference("1621-transition", SCORE)
    _, x, t, y, phase, novel = direct.load()
    _, base = study.timed.inputs()
    groups = subsets(phase, t)
    weights = paired.draws()
    rows = {}
    for i, m in enumerate(study.split.MODELS):
        extra = controls(previous[m], "r1621", 364)
        prior, all_off = (
            study.combine(gate, carry_temp[i], carry[0, i])
            for carry_temp in original[:2]
        )
        for k, v in (("r1619", prior), ("r1621", all_off)):
            np.testing.assert_allclose(
                extra[k], ((v - y) ** 2).mean((1, 2)), atol=1e-12, rtol=0
            )
        arms = {
            mode: routes(i, gate, instant, carry[0])
            for mode, instant in zip(trial.MODES, temp, strict=True)
        }
        focus = "internal_internal"
        p = arms["fault"][focus]
        other = arms["other"][focus]
        for mode, z in arms.items():
            np.testing.assert_allclose(z["off_off"], base, atol=1e-12, rtol=0)
            for k, v in z.items():
                if mode != "fault" or k != focus:
                    extra[f"direction_{mode}_{k}"] = ((v - y) ** 2).mean((1, 2))
        assert len(extra) == 396
        row = evaluate(p, extra, base, x, t, y, phase, novel)
        results = {}
        for mode, z in arms.items():
            refs = {"removed": base, "r1619": prior, "r1621": all_off}
            refs.update(
                {
                    a + "_" + c: z[a + "_" + c]
                    for a, c in product(("linear", "bilinear"), repeat=2)
                }
            )
            if mode == "fault":
                refs.update(
                    other=other, noTemp=z["off_internal"], noCarry=z["internal_off"]
                )
            results[mode] = stats(z[focus], refs, y, groups, weights)
        point = results["fault"]["r1619"]
        ref = previous[m]["paired"]["rise"]["r1619"]
        for k in groups:
            np.testing.assert_allclose(
                point[k]["mean"] + results["other"]["r1619"][k]["mean"],
                ref[k]["mean"],
                atol=1e-12,
                rtol=0,
            )
        assert ref["faultMatched"]["mean"] > 0 > ref["stable"]["mean"]
        tests = {
            "preserve": point["faultMatched"]["mean"]
            >= ref["faultMatched"]["mean"] / 2,
            "protect": point["stable"]["mean"] > ref["stable"]["mean"] / 2,
            "overall": point["all"]["mean"] > 0,
        }
        rows[m] = row | {"paired": results, "predictions": tests}
    return {
        "run": 1623,
        "forecasts": LOCK,
        "controls": SCORE,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "counts": {
            k: [int((mask & g).sum()) for mask in parts] for k, g in groups.items()
        },
        "predictionMet": all(
            all(rows[m]["predictions"].values()) for m in ("olmo-1b", "qwen-2b")
        ),
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
