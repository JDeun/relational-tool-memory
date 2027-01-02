"""Read one completed R1056 proof without issuing a joint decision."""

import argparse

import numpy as np
import rtm_age_active_score as s
import torch


def partial(model):
    assert model in s.MODELS
    path = s.root / f"rtm-autoresearch-1056-{model}.json.gz"
    raw, meta = s.verify(model, s.b.fresh.read(path))
    assert meta["valid"]
    doc, inputs, values = s.controls()
    rows = s.direct.inputs()["held"]["x"]
    preds = s.direct.predict(rows, raw["residual"])
    errors = {}
    for k in ("removed", "retracted", "currentOnly", "restored"):
        ref = preds if k == "restored" else doc["base"]
        alt = s.direct.predict(rows, raw[k])
        errors[k + "Forecast"] = max(
            float(np.abs(np.asarray(z) - ref[m][name]).max())
            for m, a in alt.items()
            for name, z in a.items()
        )
    assert max(errors.values()) <= 1e-6
    meta["checks"].update(errors)
    row = s.assess(inputs, values, doc, model, preds)
    return {
        "run": 1056,
        "partial": True,
        "model": model,
        "newTargets": 0,
        "source": s.train.DIGEST,
        "forecasts": s.FROZEN,
        "result": row | meta | {"sha256": s.b.decoder.sha256_file(path)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=s.MODELS)
    torch.set_num_threads(1)
    s.b.decoder.print_report(partial(parser.parse_args().model))
