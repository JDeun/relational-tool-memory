"""R8628. Separate value of historical supervision, opposed writes, and a second view."""

import numpy as np
import rtm_repair_memodayteach_data as data
from rtm_repair_memodayscope_score import difference, stack
from rtm_repair_memodayselect_policy import DIRECT
from rtm_repair_memodayteach_cost import summarize
from rtm_repair_memodayteach_grade import SEED, grade
from rtm_repair_memodayteach_text import bank

COMPARE = (1, 2, 3, 4, 15, 16, 21)


def effects(pred, target):
    before = pred[:, :, COMPARE]
    after = pred[:, :, 0:1]
    return {
        "changedVs": (after != before).sum((3, 4)),
        "fixed": ((before != target) & (after == target)).sum((3, 4)),
        "broken": ((before == target) & (after != target)).sum((3, 4)),
    }


def drift(raw, main):
    wrong, restored = raw["receipt"].argmax(-1).transpose(1, 0, 2, 3)
    g = raw["general"]
    if g.shape != (3, 3, 120, 4) or (g[..., 1] < 0).any() or not np.isfinite(g).all():
        raise ValueError("Invalid general-input probes")
    return {
        "changed": (wrong != main).sum((1, 2)),
        "restoreError": (restored != main).sum((1, 2)),
        "disabledMax": g[..., 0].max((0, 2)),
        "forcedKL": g[..., 1].mean((0, 2)),
        "forcedFlip": (g[..., 2] != g[..., 3]).mean((0, 2)),
        "sourceChanges": ((raw["margin"] >= 0) != (raw["student"] >= 0)).sum(1),
        "hardChanges": ((raw["hardMargin"] >= 0) != (raw["hardStudent"] >= 0)).sum(1),
        "zeroMargin": (raw["margin"] == 0).sum(1),
    }


def report():
    order = np.random.default_rng(data.SHUFFLE).permutation(256)
    np.testing.assert_array_equal(data.read(8623)["prompts"], np.array(bank())[order])
    frozen = data.read(8627)
    pred = frozen["prediction"]
    out = grade(pred, data.read(8624)["test"], order)
    out.update(difference(pred, out["target"]))
    out.update(effects(pred, out["target"]))
    out["bestDirect"] = np.asarray(DIRECT)[out["rate"][:, :, DIRECT].argmax(-1)]
    out["mismatch"] = frozen["mismatch"]
    stats, rows = [], []
    for j, n in enumerate((8625, 8626)):
        raw = data.read(n)
        rows.append(drift(raw, pred[j, :, 0]))
        stats.append(summarize(raw, out["target"], ~out["mismatch"][j].any(0)))
    out.update(stack(rows))
    out.update({"cost_" + k: x for k, x in stack(stats).items()})
    out["saves"] = out["cost_valid"][:, [0, 3]].all(1)
    for k in ("cost_wallSum", "cost_joulesPerCorrect"):
        out["saves"] &= out[k][:, 0] <= 0.95 * out[k][:, 3]
    return {
        "run": 8628,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8623, 8628)],
        "arms": data.ARMS,
        "timed": data.TIMED,
        "seed": SEED,
        "changes": COMPARE,
        "contrast": (1, 2, "bestDirect", 11, 12, 13, 18, 19, 20, 3, 4, 15, 21, 16),
        "layout": "Difference against each control; resample templates and orders. Only first-seed timings. Isolate source vs native day errors and direct student vs opposed interventions.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8628, "score"), *report())
