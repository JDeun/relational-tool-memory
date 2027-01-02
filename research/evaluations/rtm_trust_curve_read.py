"""Verify and score one published R1064 proof without making a joint decision."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rtm_recheck_curve_score as study
import torch


def partial(model):
    assert model in study.MODELS
    path = study.root / f"rtm-autoresearch-1064-{model}.json.gz"
    with TemporaryDirectory() as folder, patch.object(study, "MODELS", (model,)):
        source = Path(folder)
        (source / f"r1064-{model}.json.gz").symlink_to(path.resolve(strict=True))
        doc = study.report(source)
    row = doc.pop("models")[model]
    assert row["valid"] and row["sha256"] == study.b.decoder.sha256_file(path)
    doc.pop("pass")
    return {**doc, "model": model, "partial": True, "result": row}


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=study.MODELS, required=True)
    study.b.decoder.print_report(partial(p.parse_args().model))
