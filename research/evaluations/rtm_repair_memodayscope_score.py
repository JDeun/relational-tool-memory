"""R8568. Separate scope selection errors from day transmission errors."""

import numpy as np
import rtm_repair_memodayscope_data as data
from rtm_repair_memodayscope_clock import summarize
from rtm_repair_memodayscope_grade import SEED, grade
from rtm_repair_memodayscope_text import bank


def stack(rows):
    return {k: np.stack([x[k] for x in rows]) for k in rows[0]}


def difference(pred, target):
    primary, copy = pred[:, :, 0], pred[:, :, 14]
    right = primary == target
    correct = copy == target

    def count(mask):
        return mask.sum(axis=(-1, -2))

    return {
        "writeFix": count(right & ~correct),
        "writeBreak": count(~right & correct),
        "writeChanges": count(primary != copy),
        "faithful": (primary == copy).mean(axis=(1, 2, 3)),
        "sourceErrors": count(~correct),
        "finalErrors": count(~right),
    }


def diagnostic(raw, main):
    wrong, restored = raw["receipt"].argmax(-1).transpose(1, 0, 2, 3)
    gen = raw["general"]
    if gen.shape != (3, 2, 120, 4) or (gen[:, :, :, 1] < 0).any():
        raise ValueError("Expected two forced interventions per seed")
    return {
        "changed": (wrong != main).sum(axis=(1, 2)),
        "restoreError": (restored != main).sum(axis=(1, 2)),
        "disabledMax": gen[..., 0].max(axis=(0, 2)),
        "forcedKL": gen[..., 1].mean(axis=(0, 2)),
        "forcedFlip": (gen[..., 2] != gen[..., 3]).mean(axis=(0, 2)),
        "parameters": raw["params"],
        "seconds": raw["fitSeconds"],
    }


def report():
    canonical = np.random.default_rng(data.SHUFFLE).permutation(256)
    np.testing.assert_array_equal(
        data.read(8563)["prompts"], np.asarray(bank())[canonical]
    )
    policy = data.read(8567)
    pred = policy["prediction"]
    out = grade(pred, data.read(8564)["test"], canonical)
    out.update(difference(pred, out["target"]))
    raw = [data.read(n) for n in (8565, 8566)]
    out.update(stack([diagnostic(x, pred[j, :, 0]) for j, x in enumerate(raw)]))
    for k, v in stack([summarize(x) for x in raw]).items():
        out["cost_" + k] = v
    out["timedMismatch"] = policy["timedMismatch"]
    out["timeValid"] = out["timedMismatch"] == 0
    out["bestDirect"] = out["rate"][:, :, 3:11].argmax(-1) + 3
    return {
        "run": 8568,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8563, 8564, 8565, 8566, 8567)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "contrast": [
            "noSteer",
            "mlpWrite",
            "bestDirect",
            "off",
            "noEpisode",
            "noRelation",
        ],
        "timed": data.TIMED,
        "seeds": data.SEEDS,
        "bootstrap": [SEED, 856805],
        "layout": "Model then overall or paired. Pooled rates, source keep and ignore, English and Korean. Fix and break relative to copying the internal selector. General items report steering then day insertion. Cost by model, batch size 1 or 8, timed arm; changes compare arm zero to other timed arms. Do not interpret timings on mismatched outputs.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8568, "score"), *report())
