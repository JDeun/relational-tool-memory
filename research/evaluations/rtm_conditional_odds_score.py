"""R989. Paired comparison of within-cause and between-cause updates."""

import numpy as np
import rtm_conditional_odds as odds
import torch

DIGEST = "976ace2112a2eb055b32d2b5b00b44e9a971c8e298cd62e4943063c8b39979a4"


def verify():
    data, preds = odds.aligned.verify()
    doc = odds.b.fresh.read(odds.PATH)
    assert odds.trial.digest(doc) == DIGEST == odds.trial.digest(odds.predictions(data))
    return data, preds | {k: np.asarray(v) for k, v in doc["predictions"].items()}


def report():
    _, preds = verify()
    results = odds.aligned.evaluate(
        preds, ("outcomeBilinear", "outcomeLinear", "outcomeShared")
    )
    return {
        "run": 989,
        "heldTargets": preds["removed"].size,
        "newTargets": 0,
        "predictions": DIGEST,
        "controls": odds.aligned.PRED,
        "results": results,
        "pass": results["outcomeBilinear"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    odds.b.decoder.print_report(report())
