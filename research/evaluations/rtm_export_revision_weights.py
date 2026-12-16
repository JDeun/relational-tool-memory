"""Export the R665 relationship tables for the product reader."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from safetensors.torch import save
import numpy as np
import torch

import rtm_active_approval_structure as experiment
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_paired_revision_held_forecast as trial
import rtm_parser_source_transfer as transfer
from rtm_model.revision_memory import ARMS, RevisionWeights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--expanded-result", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    acceptance = json.loads(args.accepted.read_bytes())
    assert acceptance["run"] == trial.RUN and acceptance["accepted"] and acceptance["replicated"]
    assert acceptance["candidate"] == ARMS[0] and acceptance["selectionSha256"] == grouped.seal(trial.binding(args))
    source = experiment.calibration_source(args.source)
    offered, prior, _, _ = transfer.models(stage.load_archive(args.history), stage.load_archive(args.expanded), source)
    models = torch.as_tensor(np.stack([[offered[arm][route] for route in (0, 1)] for arm in ARMS]))
    raw = save({"models": models, "prior": torch.as_tensor(prior)})
    digest = sha256(raw).hexdigest()
    RevisionWeights(models, torch.as_tensor(prior), digest)
    with args.output.open("xb") as handle:
        handle.write(raw)
    print(digest)
