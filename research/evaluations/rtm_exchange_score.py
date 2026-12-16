"""R990. Evaluate locked joint updates and same-weight ablations."""

import numpy as np
import rtm_exchange_direct as joint
import torch

DIGEST = "b232a199782b4d7dcb474b8bb0a2f0f09799795b2ecbd290ddfefb6409d8d41a"


def verify():
    data, controls = joint.ref.verify()
    doc = joint.b.fresh.read(joint.PATH)
    assert (
        joint.trial.digest(doc) == DIGEST == joint.trial.digest(joint.predictions(data))
    )
    return (
        data,
        controls | {k: np.asarray(v) for k, v in doc["predictions"].items()},
        doc,
    )


def report():
    _, preds, doc = verify()
    results = joint.odds.aligned.evaluate(preds, joint.NAMES)
    key = joint.NAMES[0]
    _, _, _, y, _, _ = joint.odds.aligned.direct.load()
    loss = (preds[key] - y) ** 2
    ablations = {
        k: (((np.asarray(v) - y) ** 2 - loss).mean((1, 2))).tolist()
        for k, v in doc["only"].items()
    }
    return {
        "run": 990,
        "heldTargets": y.size,
        "newTargets": 0,
        "predictions": DIGEST,
        "controls": joint.ref.DIGEST,
        "results": results,
        "gainOverSingleBranch": ablations,
        "previousErrors": doc["previousErrors"],
        "maxExchangeError": max(r["exchangeError"] for r in doc["training"].values()),
        "pass": results[key]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    joint.b.decoder.print_report(report())
