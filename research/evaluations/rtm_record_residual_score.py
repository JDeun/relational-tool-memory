"""R1140. Test what survives subtracting direct predictors of the model effect."""

import argparse
import json
from pathlib import Path

import rtm_record_residual as test
import torch

prior, study, b, digest = test.prior, test.study, test.b, test.digest
LOCK = "6e177861707c4701b0b1c82e4aaaf54534ba00a95e0f724bfa28657c5c35f7ee"
PRIMARY = "projection_align_residual"


def report(folder):
    doc = b.fresh.read(test.PATH)
    assert digest(doc) == LOCK and doc == test.prepare()
    ref = json.loads((study.root / "rtm-autoresearch-1138-update.json").read_bytes())
    assert ref["forecasts"] == doc["source"]
    result = prior.report(folder, extension=doc, primary=PRIMARY)
    for m, row in result["models"].items():
        before = ref["models"][m]
        assert {k: row["brier"][k] for k in before["brier"]} == before["brier"]
        assert len(row["vs"]) == 104 and row["sha256"] == before["sha256"]
        effects = {}
        for mode in ("align", "external"):
            fit, residual, full = (
                "projection_" + mode + "_fit",
                "projection_" + mode + "_residual",
                "evidence_internal_" + mode,
            )
            values = {}
            for group in (
                "all",
                "before",
                "rule",
                "fault",
                "ruleReturn",
                "faultReturn",
            ):

                def gain(k, row=row, group=group):
                    return 0.0 if k == PRIMARY else row["vs"][k][group]["gain"]

                a, c = prior.old.contributions(
                    gain("evidence"), gain(fit), gain(residual), gain(full)
                )
                values[group] = {"fit": a, "residual": c, "joint": a + c}
                if mode == "align":
                    assert (
                        abs(
                            values[group]["joint"]
                            - before["vs"]["evidence"][group]["gain"]
                        )
                        < 1e-12
                    )
            effects[mode] = values
        row["contributions"] = effects
    return result | {"forecasts": LOCK, "prior": digest(ref), "fits": doc["fits"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    b.decoder.print_report(report(parser.parse_args().folder))
