"""R992. Score committed canonical orientation forecasts against all earlier direct controls."""

import numpy as np
import rtm_orientation_direct as canonical
import torch

DIGEST = "fbc81d6cc12692a25ef6fa4a89e6fcfe064327b8e0b7f2be177eea09031e057f"
aligned = canonical.joint.odds.aligned


def verify():
    data, controls, _ = canonical.prior.verify()
    doc = canonical.b.fresh.read(canonical.PATH)
    assert (
        canonical.trial.digest(doc)
        == DIGEST
        == canonical.trial.digest(canonical.predictions(data))
    )
    return (
        data,
        controls | {k: np.asarray(v) for k, v in doc["predictions"].items()},
        doc,
    )


def report():
    _, preds, doc = verify()
    results = aligned.evaluate(preds, canonical.NAMES)
    return {
        "run": 992,
        "heldTargets": preds["removed"].size,
        "newTargets": 0,
        "predictions": DIGEST,
        "controls": canonical.prior.DIGEST,
        "results": results,
        "ties": doc["ties"],
        "flipped": doc["flipped"],
        "maxExchangeError": max(r["exchangeError"] for r in doc["training"].values()),
        "pass": results[canonical.NAMES[0]]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    canonical.b.decoder.print_report(report())
