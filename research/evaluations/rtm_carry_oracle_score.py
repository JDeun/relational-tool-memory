"""R1590. Separate perfect cause information from knowledge of the target."""

import json

import numpy as np
import rtm_carry_duration_score as paired
import rtm_carry_oracle as study
import torch

b, root, direct = study.b, study.root, paired.direct
LOCK = "327dfd709f1679015748b2f8b1eb3d9c274518a5ec5a49323b5e60591d98f9fb"
OLD = "a2e6ccf1b17dc7b27052acf25a0edb86616bc0723a33e696c3e4f8060227ff13"


def report():
    path = root / "rtm-autoresearch-1586-preserve.json"
    assert b.decoder.sha256_file(path) == OLD
    old = json.loads(path.read_bytes())
    doc = b.fresh.read(study.PATH)
    assert study.timing.digest(doc) == LOCK
    base, changed, broken = np.moveaxis(np.asarray(doc["predictions"]), -1, 0)
    np.testing.assert_allclose(base, study.prior.timed.inputs()[1], atol=1e-12, rtol=0)
    _, _, t, y, phase, _ = direct.load()
    assert direct.phases.NAMES[1:3] == ("changedRule", "inspectionFault")
    assert np.isin(y, [0, 1]).all()
    active = (phase == 1) | (phase == 2)
    correct = np.where(phase == 1, changed, np.where(phase == 2, broken, base))
    wrong = np.where(phase == 1, broken, np.where(phase == 2, changed, base))
    choose = np.where((correct - y) ** 2 <= (wrong - y) ** 2, correct, wrong)
    optional = np.where((correct - y) ** 2 <= (base - y) ** 2, correct, base)
    weights = paired.draws()
    result = {}
    for name, p in {
        "correct": correct,
        "reversed": wrong,
        "outcome": choose,
        "optional": optional,
    }.items():
        np.testing.assert_array_equal(p[~active], base[~active])
        loss = (p - y) ** 2
        delta = (base - y) ** 2 - loss
        panels = {}
        for i, k in enumerate(direct.phases.IDS):
            refs = {m: row["panels"][k] for m, row in old["models"].items()}
            margins = {
                m: float(r["brier"] + r["margins"][r["best"]] - loss[i].mean())
                for m, r in refs.items()
            }
            panels[k] = {
                "vsRemoved": float(delta[i].mean()),
                "vsBest": margins,
                "allAtLeast": min(margins.values()) >= 0.0005,
            }
        detail = {
            label: paired.estimate(delta, weights, mask)
            for label, mask in {
                "all": np.ones_like(active),
                "active": active,
                "rule": phase == 1,
                "fault": phase == 2,
            }.items()
        }
        contributions = {
            label: float((delta * mask).mean())
            for label, mask in {"rule": phase == 1, "fault": phase == 2}.items()
        }
        assert abs(sum(contributions.values()) - delta.mean()) < 1e-12
        result[name] = {
            "panels": panels,
            "paired": detail,
            "contributions": contributions,
            "phases": direct.phases.gain_groups(
                loss, (base - y) ** 2, t, direct.phases.phase_masks(phase)
            ),
        }
    return {
        "run": 1590,
        "parent": OLD,
        "forecasts": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "results": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
