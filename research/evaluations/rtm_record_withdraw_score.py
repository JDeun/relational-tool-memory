"""R1134. Check the identical R1034 panel, then score causal-direction decisions."""

import argparse
import json
from pathlib import Path

import rtm_record_withdraw_direction as study
import torch

LOCK = "6d5df91c1726440fcb2ac1b77cd9633b85babcb45be6939cf9f9974183e4eb02"


def report(folder):
    doc = study.b.fresh.read(study.PATH)
    assert study.digest(doc) == LOCK and doc == study.prepare()
    prior = json.loads(
        (study.root / "rtm-autoresearch-1034-internal.json").read_bytes()
    )
    result = study.trial.report(folder, extension=doc)
    assert result["original"] == doc["source"] == prior["original"]
    for m, row in result["models"].items():
        ref = prior["models"][m]
        assert row["sha256"] == ref["sha256"] == doc["proofs"][m]["sha256"]
        assert {k: row["brier"][k] for k in ref["brier"]} == ref["brier"]
        assert len(row["vs"]) == 70
        assert row["drift"] <= 1e-12
    return result | {"forecasts": LOCK, "prior": study.digest(prior)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    study.b.decoder.print_report(report(parser.parse_args().folder))
