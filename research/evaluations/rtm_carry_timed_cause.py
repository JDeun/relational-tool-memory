"""R1617. Post-hoc assessment of the cause-only R1114 projections."""

import json

import numpy as np
import rtm_carry_envelope_score as previous
import rtm_timing_score as timing
import torch

LOCK = "4b590ac9b87c9e03de05f09d4b5300975758419aa8a8eaa382c5909f267e5407"
SCORE = "3bbec5c328077e8268376a1384ab6a58011edf30d86a7da318a6f913f3ad786c"
b, direct, paired = previous.b, previous.direct, previous.study.previous.paired


def report():
    doc = b.fresh.read(timing.trial.archive(1114))
    assert timing.digest(doc) == LOCK
    ref = b.fresh.read(timing.trial.archive(1113))
    assert timing.digest(ref) == timing.LOCKS[1113]
    path = timing.trial.root / "rtm-autoresearch-1114-compare.json"
    assert b.decoder.sha256_file(path) == SCORE
    old = json.loads(path.read_bytes())["results"]["1114"]["rows"]
    rows = {}
    prior = previous.reference()
    _, x, t, y, phase, novel = direct.load()
    _, mass = timing.trial.read()
    base = mass.numpy()[..., 1].sum(-1).reshape(y.shape)
    draws = paired.draws()
    risks = {
        key: np.array(ref["predictions"][f"canonical{key}_cause"])
        for key in ("Bilinear", "Linear")
    }
    masks = {
        "all": np.ones_like(y, dtype=bool),
        "stable": phase == 0,
        "changed": phase == 1,
        "fault": phase == 2,
        "returned": phase >= 3,
    }
    legacy = b.fresh.read(timing.trial.archive(1101))
    canonical = b.fresh.read(timing.trial.archive(1102))
    assert (
        timing.digest(legacy) == timing.old.FIRST
        and timing.digest(canonical) == timing.CANONICAL
    )
    for m in timing.trial.replay.models:
        assert doc["proofs"][m]["valid"] and doc["proofs"][m]["ordinary"]
        p = np.array(doc["predictions"][m + "_cause"])
        both = np.array(doc["predictions"][m + "_both"])
        extra = previous.controls(prior[m])
        # R1614 inherited the legacy labels. R1114 uses those labels for
        # canonical scores, with the original scores prefixed by original_.
        for reader in (m, "linear", "bilinear"):
            for mode in ("carry", "current", "half", "history", "negative"):
                label = f"{reader}_{mode}"
                risk = extra.pop(label)
                np.testing.assert_allclose(
                    risk,
                    ((np.asarray(legacy["predictions"][label]) - y) ** 2).mean((1, 2)),
                    atol=1e-12,
                    rtol=0,
                )
                extra["original_" + label] = risk
                extra[label] = (
                    (np.asarray(canonical["predictions"][label]) - y) ** 2
                ).mean((1, 2))
        panels = [old[m]["panels"][k] for k in direct.phases.IDS]
        name = f"r1114_{m}_cause"
        for k in sorted(set(panels[0]["margins"]) - {"best908"}):
            risk = np.array([r["brier"] + r["margins"][k] for r in panels])
            if k == name:
                np.testing.assert_allclose(
                    risk, ((p - y) ** 2).mean((1, 2)), atol=1e-12, rtol=0
                )
            elif k in extra:
                np.testing.assert_allclose(extra[k], risk, atol=1e-12, rtol=0)
            else:
                extra[k] = risk
        extra[f"r1114_{m}_both"] = ((both - y) ** 2).mean((1, 2))
        assert name not in extra
        for label, val in (
            ("shape_prior_timing", base),
            ("r1113_canonicalLinear_cause", risks["Linear"]),
            ("r1113_canonicalBilinear_cause", risks["Bilinear"]),
        ):
            np.testing.assert_allclose(
                extra[label], ((val - y) ** 2).mean((1, 2)), atol=1e-12, rtol=0
            )
        row = direct.compare(
            p, base, y, t, phase, novel, extra, original=x[..., 1].sum(-1)
        )
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        delta = {
            k: (v - y) ** 2 - (p - y) ** 2
            for k, v in (risks | {"removed": base, "both": both}).items()
        }
        stats = {
            k: {s: paired.estimate(z, draws, mask) for s, mask in masks.items()}
            for k, z in delta.items()
        }
        rows[m] = row | {"controls": len(extra), "paired": stats}
    return {
        "run": 1617,
        "postHoc": True,
        "source": LOCK,
        "controls": previous.OLD,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
