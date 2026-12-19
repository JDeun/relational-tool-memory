"""R1138. Verify the full control set and measure distinguishable paired effects."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_record_evidence_update as test
import torch

old, b, study, digest = test.previous, test.b, test.study, test.digest
LOCK = "c8f7f4ac9ff30a5c630120c5746bc80e5264aa223f531e03f40db06fd20c9857"
PRIMARY = "evidence_internal_align"


def report(folder, *, extension=None, primary=PRIMARY):
    doc = b.fresh.read(test.PATH)
    assert digest(doc) == LOCK and doc == test.prepare()
    past = b.fresh.read(old.test.PATH)
    assert digest(past) == old.LOCK
    start = b.fresh.read(study.PATH)
    assert digest(start) == doc["prior"]
    ref = json.loads((study.root / "rtm-autoresearch-1136-consensus.json").read_bytes())
    assert ref["forecasts"] == old.LOCK
    extra = {}
    for m, arms in doc["outputs"].items():
        extra[m] = start["outputs"][m] | past["outputs"][m] | arms
        assert len(extra[m]) == 38
    run = 1138
    if extension is not None:
        run = extension["run"]
        for m, arms in extension["outputs"].items():
            assert not extra[m].keys() & arms.keys()
            extra[m].update(arms)
    result = study.trial.report(
        folder, extension={"run": run, "primary": primary, "outputs": extra}
    )
    assert result["original"] == ref["original"]
    _, _, orig, _, y, phase = old.gap.score.inputs()
    masks, _ = old.gap.visibility(phase)
    baseline = np.asarray(
        b.fresh.read(test.source.cal.PATH)["outputs"]["evidence"]["p"]
    )
    for m, row in result["models"].items():
        before = ref["models"][m]
        assert {k: row["brier"][k] for k in before["brier"]} == before["brier"]
        assert row["drift"] <= 1e-12 and len(row["vs"]) == 60 + len(extra[m])
        # Nonzero continuous weights do not encode a binary decision.
        row.pop("weightedAgreement")
        w = np.asarray(extra[m][primary])
        pred = orig["apply"] + w * (orig["ignore"] - orig["apply"])
        groups = old.gap.contrast(pred, baseline, y, masks)
        assert abs(groups["all"]["gain"] - row["vs"]["evidence"]["all"]["gain"]) < 1e-12
        row["groups"] = groups
    return result | {"forecasts": LOCK, "prior": digest(ref)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))
