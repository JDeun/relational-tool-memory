"""R1135–36. Attribute paired gains, then score precommitted consensus controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_record_consensus as test
import rtm_record_pair_gap as gap
import torch

study, b, digest = test.study, test.b, test.digest
LOCK = "3a19537e1689d96986085017bb329c4d7c4431c9a67bc99fe4030fc3617709d0"


def contributions(base, signal, direction, both):
    first = ((base - signal) + (direction - both)) / 2
    second = ((base - direction) + (signal - both)) / 2
    np.testing.assert_allclose(first + second, base - both, rtol=0, atol=1e-12)
    return first, second


def paired(history, ref):
    _, _, p, _, y, phase = gap.score.inputs()
    masks, visible = gap.visibility(phase)
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    rows = {}
    for m, arms in history["outputs"].items():
        names = [
            "bilinear_filter",
            "internal_filter",
            "bilinear_toward",
            "internal_toward",
        ]
        pred = {
            k: p["apply"] + np.asarray(arms[k]) * (p["ignore"] - p["apply"])
            for k in names
        }
        for k, x in pred.items():
            assert (
                abs(float(((x - y) ** 2).mean()) - ref["models"][m]["brier"][k]) < 1e-12
            )
            np.testing.assert_allclose(
                x[..., 0, :][~visible], x[..., 1, :][~visible], atol=1e-12, rtol=0
            )
        a, c, d, e = [pred[k] for k in names]
        signal, direction = contributions(*[(x - y) ** 2 for x in (a, c, d, e)])
        effects = {
            k: gap.score.score.contrasts(delta, phase, indices)
            for k, delta in (
                ("signal", signal),
                ("direction", direction),
                ("joint", signal + direction),
                ("difference", signal - direction),
            )
        }
        slices = [
            gap.contrast(u, v, y, masks)
            for u, v in ((c, a), (e, d), (d, a), (e, c), (e, a))
        ]
        attribution = {}
        for group in masks:
            row = {}
            for key in ("common", "gap", "gain"):
                left, right, low, high, total = [r[group][key] for r in slices]
                x, z = (left + right) / 2, (low + high) / 2
                assert abs(x + z - total) < 1e-12
                row[key] = {"signal": x, "direction": z, "joint": total}
            attribution[group] = row
        rows[m] = {
            "effects": effects,
            "groups": attribution,
            "largerSignal": effects["difference"]["all"]["gain"] > 0,
        }
    return rows


def report(folder):
    doc = b.fresh.read(test.PATH)
    assert digest(doc) == LOCK and doc == test.prepare()
    history = b.fresh.read(study.PATH)
    assert digest(history) == test.old.LOCK
    ref = json.loads((study.root / "rtm-autoresearch-1134-direction.json").read_bytes())
    assert ref["forecasts"] == test.old.LOCK
    attr = paired(history, ref)
    extra = {m: arms | doc["outputs"][m] for m, arms in history["outputs"].items()}
    result = study.trial.report(
        folder, extension={"run": 1136, "primary": "internal_both", "outputs": extra}
    )
    assert result["original"] == ref["original"]
    for m, row in result["models"].items():
        prior = ref["models"][m]
        assert {k: row["brier"][k] for k in prior["brier"]} == prior["brier"]
        assert row["drift"] <= 1e-12 and len(row["vs"]) == 82
        assert (
            abs(
                row["brier"]["internal_filter"]
                - row["brier"]["internal_toward"]
                - prior["vs"]["internal_filter"]["all"]["gain"]
            )
            < 1e-12
        )
    return result | {"attribution": attr, "forecasts": LOCK, "prior": digest(ref)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))
