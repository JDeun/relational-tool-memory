"""Export the R665 relationship tables for the product reader."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from safetensors.torch import save
import numpy as np
import torch

import rtm_active_approval_structure as experiment
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_paired_revision_held_forecast as trial
import rtm_parser_memory_holdout as holdout
import rtm_parser_paired_revision as paired
import rtm_parser_source_transfer as transfer
import rtm_query_memory_retest as retest
from rtm_model.revision_memory import ARMS, RevisionWeights


def verify_numeric(weights, archives, acceptance):
    maximum = dict.fromkeys(ARMS, 0.)
    count = 0
    for data in archives:
        assert data["run"] == trial.RUN and data["device"] == "cpu"
        accepted = acceptance["byDevice"]["cpu"]["splits"][data["split"]]
        assert accepted["forecastSeal"] == data["forecastSeal"]
        holdout.verify_trials(data, data["namespace"], trial.TOOLS, calibration_calls=data["pairedAudit"]["verifiedCalls"],
                              revision_evidence_seal=data["pairedEvidenceSeal"])
        assert data["pairedEvidenceSeal"] == grouped.seal(data["pairedEvidence"])
        evidence, _ = paired.verified_pairs(data["pairedEvidence"], data["namespace"])
        posterior = {}
        for scope, observations in evidence.items():
            policies = []
            for first, second in zip(observations[::2], observations[1::2], strict=True):
                assert (first[0], second[0]) == (0, 1) and first[1] == second[1]
                policies.append((first[1], (first[2], second[2]), (first[3], second[3])))
            posterior[scope] = weights.posterior(policies)
        for row, archived in zip(data["rows"], data["forecasts"], strict=True):
            route = row["effective"]["values"]["dispatch"]
            scope = row["effective"]["request"]["scope_id"]
            states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
            assert states[0][0] == states[1][0]
            joint = weights.relations(posterior[scope], states[0][0], route, row["query"], tuple(state[1:] for state in states))
            for name, value in zip(ARMS, joint[:, 1::2].sum(-1).tolist(), strict=True):
                maximum[name] = max(maximum[name], abs(value - archived[name]))
        count += len(data["rows"])
    assert max(maximum.values()) < 1e-10
    return {"count": count, "bundleSha256": weights.digest, "maximumProbabilityDifference": maximum}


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
    parser.add_argument("--audit", type=Path, action="append")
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
    weights = RevisionWeights(models, torch.as_tensor(prior), digest)
    if args.audit:
        assert args.output.read_bytes() == raw
        archives = [stage.load_archive(path) for path in args.audit]
        assert len(archives) == 2 and {data["split"] for data in archives} == set(retest.SPLITS)
        print(json.dumps(verify_numeric(weights, archives, acceptance), sort_keys=True, indent=2))
    else:
        with args.output.open("xb") as handle:
            handle.write(raw)
        print(digest)
