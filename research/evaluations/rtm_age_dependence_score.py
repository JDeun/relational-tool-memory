"""R1074/1075. Verify the reliability interaction on the two development panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_dependence_direct as direct
import rtm_age_reassess_score as base
import torch

b, root, source = direct.b, direct.root, direct.data
prev = base.previous
LOCK = "e87db1da83fdfe9f8e5bdbe73fd3a5935fa3750b4550da206486d1f6179b4162"


def controls():
    doc = b.fresh.read(direct.PATH)
    assert direct.digest(doc) == LOCK and doc == direct.prepare()
    assert source.LOCK == prev.train.SLOT_DIGEST == doc["source"]
    rows = b.fresh.read(source.PATH)["held"]["x"]
    off = direct.predict(rows, np.zeros(12288))
    saved = b.fresh.read(base.full.PATH)
    assert direct.digest(saved) == base.full.LOCK
    ref = json.loads((root / "rtm-autoresearch-1071-reassess.json").read_bytes())
    assert ref["forecasts"] == base.full.LOCK
    inputs, other = prev.controls()
    for name, (earlier, y, _) in inputs.items():
        part = other[name]
        part.update(
            {k: base.shape(np.asarray(v), name) for k, v in saved["forecasts"].items()}
        )
        np.testing.assert_allclose(off[name], part["reassess"], rtol=0, atol=1e-10)
        assert ref[name]["brier"] == {
            k: float(((v - y) ** 2).mean()) for k, v in (earlier | part).items()
        }
        part.update({k: np.array(v[name]) for k, v in doc["outputs"].items()})
    return rows, inputs, other


def evaluate(inputs, controls, key):
    result = base.full.score.evaluate(inputs, controls, key, "reassess")
    detail = {}
    for name, (_, y, phase) in inputs.items():
        z = controls[name]
        detail[name] = {}
        for ref in ("reassess", "slot_hidden"):
            delta = (z[ref] - y) ** 2 - (z[key] - y) ** 2
            detail[name][ref] = [float(delta[phase == i].mean()) for i in range(5)]
        if detail[name]["reassess"][2] < 0:
            result["pass"] = False
    return result | {"phaseGains": detail}


def report(folder=None):
    rows, inputs, p = controls()
    info = {
        "forecasts": LOCK,
        "inputs": source.LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
    }
    if folder is None:
        return info | {"run": 1074, **evaluate(inputs, p, "slot_bilinear")}
    known = json.loads((root / "rtm-autoresearch-1074-direct.json").read_bytes())
    assert known["forecasts"] == LOCK
    for k, (_, y, _) in inputs.items():
        for c, z in p[k].items():
            assert float(((z - y) ** 2).mean()) == known[k]["brier"][c]
    models = {}
    for m in prev.MODELS:
        path = folder / f"r1075-{m}.json.gz"
        x, meta = prev.verify(m, b.fresh.read(path), dependence=True)
        pred = direct.predict(rows, x["residual"])
        extra = {k: part | {m: pred[k]} for k, part in p.items()}
        for check in ("removed", "retracted", "currentOnly", "restored"):
            trial = direct.predict(rows, x[check])
            gap = max(
                float(
                    abs(
                        trial[k]
                        - (pred[k] if check == "restored" else p[k]["reassess"])
                    ).max()
                )
                for k in p
            )
            meta["checks"][check + "Forecast"] = gap
            meta["valid"] = meta["valid"] and gap <= 1e-6
        result = evaluate(inputs, extra, m)
        models[m] = (
            meta
            | result
            | {
                "pass": meta["valid"] and result["pass"],
                "sha256": b.decoder.sha256_file(path),
            }
        )
    return info | {
        "run": 1075,
        "models": models,
        "pass": all(row["pass"] for row in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    b.decoder.print_report(report(parser.parse_args().folder))
