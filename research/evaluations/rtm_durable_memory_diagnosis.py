"""Separate trained memory scores from the Qwen readout on sealed R521 inputs."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from hashlib import file_digest
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file

from rtm_model.memory import Observation, RelationMemory, State
from rtm_model.schema_journal import SchemaJournal
from rtm_model.schema_manifest import load_cases
from rtm_service.ledger import Ledger


def extract(database, manifest, checkpoint, weights, sealed):
    ledger = Ledger(database)
    cases = load_cases(manifest, checkpoint, weights)
    journal = SchemaJournal(ledger, cases, create=False)
    trials = {}
    for name, cohort in sealed["cohorts"].items():
        requested, = {result["revision"] for result in cohort["predictions"].values()}
        state = ledger.initial(name)
        events = ledger.history(name, 0, requested)
        assert len(events) == requested
        for row in events:
            journal._apply(state, row["event"], row["revision"] - 1)
        template = cases[name][1]
        memory = template.replay(state)
        evidence, instruments = memory._relation_rows(partial(ledger.receipt_sources, name, requested))
        queries = {}
        for raw_index, result in cohort["predictions"].items():
            index = int(raw_index)
            measured = {**memory._points[index], **{
                memory._instrument_fields[channel]: data[index] for channel, data in state["measured"].items()
            }}
            descriptor = memory.relation_projection.descriptor(measured, instruments)
            queries[raw_index] = {"descriptor": descriptor, "rejected": cohort["outcomes"][raw_index],
                                  "served": result["learned"]["probability"]}
        trials[name] = {"revision": requested, "observations": [asdict(record) for record in evidence], "queries": queries}
    with weights.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    return {"sourceRelease": sealed["releaseCommit"], "weightsSha256": digest, "cohorts": trials}


def score(fixture, weights, *, ablate=True):
    with weights.open("rb") as file:
        assert file_digest(file, "sha256").hexdigest() == fixture["weightsSha256"]
    memory = RelationMemory().eval().requires_grad_(False)
    memory.load_state_dict(load_file(weights), strict=True)
    results = {}
    for name, trial in fixture["cohorts"].items():
        evidence = [Observation(**{**row, "descriptor": tuple(row["descriptor"])}) for row in trial["observations"]]
        memory.restore(evidence, trial["revision"])
        queries = list(trial["queries"].values())
        descriptors = tuple(tuple(query["descriptor"]) for query in queries)
        raw = memory.predict(descriptors)
        assert all(probability is not None for probability in raw)
        labels = [query["rejected"] for query in queries]
        served = [query["served"] for query in queries]
        results[name] = {
            "cases": len(queries),
            "rawRange": [min(raw), max(raw)],
            "servedRange": [min(served), max(served)],
            "rawBrier": mean((p - y)**2 for p, y in zip(raw, labels, strict=True)),
            "servedBrier": mean((p - y)**2 for p, y in zip(served, labels, strict=True)),
            "rawCorrect": sum(int(p >= .5) == y for p, y in zip(raw, labels, strict=True)),
            "servedCorrect": sum(int(p >= .5) == y for p, y in zip(served, labels, strict=True)),
        }
        if ablate:
            state = State(*(getattr(memory, f"_state_{field}") for field in State._fields))
            query = memory.key.weight.new_tensor(descriptors).unsqueeze(0)
            variants = {
                "withoutRelationSlots": state._replace(relations=torch.zeros_like(state.relations)),
                "withoutExperienceValues": state._replace(values=torch.zeros_like(state.values)),
            }
            results[name]["diagnosticReadAblations"] = {}
            for variant, masked in variants.items():
                with torch.inference_mode():
                    estimates = memory.read_state(masked, query)[0].sigmoid().tolist()
                results[name]["diagnosticReadAblations"][variant] = {
                    "range": [min(estimates), max(estimates)],
                    "brier": mean((p - y)**2 for p, y in zip(estimates, labels, strict=True)),
                }
    return results


def grouping_sensitivity(fixture, weights):
    results = {}
    for deduplicate in (False, True):
        variant = deepcopy(fixture)
        for trial in variant["cohorts"].values():
            if deduplicate:
                distinct = {}
                for record in trial["observations"]:
                    key = tuple(record["descriptor"]), record["rejected"]
                    distinct.setdefault(key, record)
                trial["observations"] = list(distinct.values())
            for record in trial["observations"]:
                record["group"] = record["identity"]
        name = "singletonByDescriptor" if deduplicate else "singletonByExecution"
        results[name] = {scope: summary["rawBrier"] for scope, summary in score(variant, weights, ablate=False).items()}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", type=Path)
    mode.add_argument("--sealed", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.sealed:
        if not all((args.database, args.manifest, args.checkpoint)):
            parser.error("Extracting projected evidence requires the copied ledger, manifest and checkpoint.")
        data = extract(args.database, args.manifest, args.checkpoint, args.weights, json.loads(args.sealed.read_text()))
        result = {**data, "scores": score(data, args.weights), "groupingSensitivity": grouping_sensitivity(data, args.weights)}
    else:
        data = json.loads(args.fixture.read_text())
        result = {"scores": score(data, args.weights), "groupingSensitivity": grouping_sensitivity(data, args.weights)}
    print(json.dumps(result, indent=2, sort_keys=True))
