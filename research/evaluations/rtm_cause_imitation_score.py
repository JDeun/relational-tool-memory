"""R994. Separate the paired contribution of score imitation and remaining variation."""

import json

import numpy as np
import rtm_cause_imitation as task
import torch

DIGEST = "d7dd72816788d7c78ef38e4dcbb61af28ab751b0cbd920a9e585ef8cc887b0b7"
direct = task.direct


def report():
    doc = task.b.fresh.read(task.PATH)
    assert task.trial.digest(doc) == DIGEST
    return evaluate(doc, task.build())


def evaluate(doc, check):
    data, x, t, y, phase, novel = direct.load()
    controls, history = direct.controls(data, x)
    assert (
        history
        == json.loads((task.ROOT / "rtm-autoresearch-911-mixture.json").read_bytes())[
            "training"
        ]
    )
    reference = json.loads(
        (task.ROOT / "rtm-autoresearch-912-internal.json").read_bytes()
    )["models"]
    base = x[..., 1].sum(-1)
    models = {}
    for model, archive in doc["models"].items():
        assert archive["proof"] == reference[model]["sha256"]
        preds = {k: np.asarray(v) for k, v in archive["predictions"].items()}
        for k, v in preds.items():
            np.testing.assert_allclose(
                v, check["models"][model]["predictions"][k], atol=1e-10, rtol=0
            )
        losses = {
            k: (v - y) ** 2 for k, v in (controls | preds | {"removed": base}).items()
        }
        extra = {k: v.mean((1, 2)) for k, v in losses.items() if k != "residual"}
        result = direct.compare(preds["residual"], base, y, t, phase, novel, extra)
        a, c, d, e = [
            losses[k] for k in ("removed", "imitation", "residual", "internal")
        ]
        pieces = {
            "imitation": ((a - c) + (d - e)) / 2,
            "residual": ((a - d) + (c - e)) / 2,
        }
        np.testing.assert_allclose(sum(pieces.values()), a - e, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            (a - e).mean((1, 2)),
            [reference[model]["panels"][str(k)]["gain"] for k in direct.phases.IDS],
            atol=1e-12,
            rtol=0,
        )
        models[model] = result | {
            "explained": [r["explained"] for r in archive["stats"]],
            "contributions": {k: v.mean((1, 2)).tolist() for k, v in pieces.items()},
            "imitationGain": (a - c).mean((1, 2)).tolist(),
        }
    return {
        "run": doc["run"],
        "heldTargets": y.size,
        "newTargets": 0,
        "predictions": task.trial.digest(doc),
        "models": models,
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    task.b.decoder.print_report(report())
