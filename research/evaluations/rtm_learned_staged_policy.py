"""Fit stage-specific relation memory without labeling unexecuted parser stages."""

import argparse
import gzip
import json
import sys
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import rtm_clean_input_admission as geometry
import rtm_grouped_memory_training as grouped
import rtm_signed_stage_cause_diagnostic as signed
import rtm_stage_cause_diagnostic as trial
import rtm_staged_relation_prior as memory
import torch
from pydantic import Field
from rtm_matched_route_revalidation import persistent_http_tool

TRAIN, EVALUATE = 593, 594
NAMESPACE = "rtm/593-594/staged-policy-learning"
TRAIN_PER_COHORT = 256
TRANSPORTS = ("openapi", "mcp")
ARMS = ("jointStage", "jointBeforeInspection", "separateStage", "frequencyEM", "uniform", "legacyTransfer",
        "heldReference")
class StageRequest(trial.Request):
    episode: int = Field(ge=0, lt=1152)


API = {"openapi": "3.1.0", "info": {"title": "Conditional stage validation", "version": "1"},
       "paths": {trial.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
           "schema": StageRequest.model_json_schema()}}}}}}}


@cache
def world(episode):
    training_limit = TRAIN_PER_COHORT * len(geometry.COHORTS)
    training = episode < training_limit
    size = TRAIN_PER_COHORT if training else geometry.PER_COHORT
    panel, site = divmod(episode if training else episode - training_limit, size)
    group = geometry.COHORTS[panel]
    rng = Random(f"{NAMESPACE}/{'development' if training else 'held'}/{episode}")
    word = rng.choice(geometry.structure()[group]["train" if training else "held"])
    query = rng.randrange(4)
    inspection = rng.choice(tuple(point for point in range(4) if point != query))
    return group, word, site % len(grouped.TOOLS), query, inspection


provider = partial(signed.provider, case_world=world, namespace=NAMESPACE)


def route(episode):
    return TRANSPORTS[(episode // len(grouped.TOOLS)) % 2]


def receive(calls, episode):
    role = route(episode)
    return partial(signed.take, calls[role], role, episode, namespace=NAMESPACE)


def state_from(initial, inspection=None):
    assert [packet["request"]["profile"] for packet in initial] == [0, 1, 2, 3]
    approval = [packet["approval"] for packet in initial]
    observed = [(packet["request"]["profile"], packet["rejected"]) for packet in initial
                if "parser" in packet["packet"]["executed_steps"]]
    if inspection is not None:
        observed.append((inspection["request"]["profile"], inspection["rejected"]))
    return memory.write(approval, observed)


def train_capture(calls, release):
    rows = []
    for episode in range(TRAIN_PER_COHORT * len(geometry.COHORTS)):
        _, _, kind, _, inspection = world(episode)
        capture = receive(calls, episode)
        initial = [capture(point, "initial", point) for point in range(4)]
        witness = capture(inspection, "inspection", 32)
        rows.append({"episode": episode, "tool": grouped.TOOLS[kind], "transport": route(episode),
                     "initial": initial, "inspection": witness})
    return {"run": TRAIN, "release": release, "evidenceSeal": grouped.seal(rows), "rows": rows}


def load_archive(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def verify_training(archive):
    assert archive["run"] == TRAIN and grouped.seal(archive["rows"]) == archive["evidenceSeal"]
    assert len(archive["rows"]) == TRAIN_PER_COHORT * len(geometry.COHORTS)
    states = []
    for episode, row in enumerate(archive["rows"]):
        assert row["episode"] == episode and row["transport"] == route(episode)
        capture = partial(signed.verify_packet, row["transport"], namespace=NAMESPACE)
        for packet in (*row["initial"], row["inspection"]):
            assert packet["request"]["episode"] == episode
            assert capture(packet["request"], packet["packet"]) == packet
        assert all(packet["request"]["phase"] == "initial" for packet in row["initial"])
        assert row["inspection"]["request"]["phase"] == "inspection"
        states.append(state_from(row["initial"], row["inspection"]))
    return states


def fit(training, output, release):
    archive = load_archive(training)
    states = verify_training(archive)
    separate, joint = memory.features()
    result = {"run": TRAIN, "fitRelease": release, "trainingSeal": archive["evidenceSeal"], "trainingPolicies": len(states),
              "fullyExposedParserMaps": sum(known == 15 for _, known, _ in states),
              "observedParserCells": sum(known.bit_count() for _, known, _ in states),
              "joint": memory.fit(joint, states), "separate": memory.fit(separate, states),
              "frequencyEM": memory.frequency_em(states), "regularization": memory.REGULARIZATION}
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def distributions(path):
    record = json.loads(path.read_text())
    separate, joint = memory.features()
    return {"jointStage": memory.distribution(joint, record["joint"]),
            "separateStage": memory.distribution(separate, record["separate"]),
            "frequencyEM": np.asarray(record["frequencyEM"]["probabilities"]), "uniform": np.full((16, 16), 1 / 16)}


def predictions(models, legacy, before, state, ordinary, stages, inspection, query, name):
    values = {key: memory.probability(prior, state, query) for key, prior in models.items()}
    oracle = np.isin(geometry.WORDS, geometry.structure()[name]["held"]).astype(float)
    values.update(jointBeforeInspection=memory.probability(models["jointStage"], before, query),
                  legacyTransfer=trial.revised(legacy, ordinary, inspection, query, stages=stages),
                  heldReference=trial.revised(oracle, ordinary, inspection, query, stages=stages))
    return values


def summary(rows):
    report = {}
    for group in ("all", *geometry.COHORTS, "parserNotReached", "parserAlreadyObserved"):
        subset = [row for row in rows if group in ("all", row["cohort"]) or group == row["queryExposure"]]
        scores = {arm: [((.5 if (value := row["predictions"][arm]) is None else value) - row["actual"]["rejected"]) ** 2
                        for row in subset] for arm in ARMS}
        changes = {}
        for control in ARMS[1:]:
            deltas = [a - b for a, b in zip(scores[control], scores["jointStage"], strict=True)]
            changes[control] = {"gain": mean(deltas), "interval": grouped.confidence_interval(deltas)}
        report[group] = {"policies": len(subset), "brier": {arm: mean(scores[arm]) for arm in ARMS}, "jointOver": changes,
                         "expectedInspectionGain": mean(row["expectedGain"] for row in subset)}
    return report


def evaluate(path, legacy_path, calls, release):
    models = distributions(path)
    legacy = geometry.priors(legacy_path)["jointMemory"]
    rows = []
    first = TRAIN_PER_COHORT * len(geometry.COHORTS)
    for episode in range(first, first + geometry.PER_COHORT * len(geometry.COHORTS)):
        name, _, kind, query, _ = world(episode)
        capture = receive(calls, episode)
        initial = [capture(point, "initial", point) for point in range(4)]
        approval = [packet["approval"] for packet in initial]
        ordinary = [packet["rejected"] for packet in initial]
        before = state_from(initial)
        lawful = tuple(point for point in range(4) if point != query)
        unobserved = tuple(point for point in lawful if not before[1] & (1 << point))
        picked, gain = memory.best_inspection(models["jointStage"], before, query, unobserved or lawful)
        seal = grouped.seal({"initial": initial, "inspectionPoint": picked, "query": query})
        inspection = capture(picked, "inspection", 32)
        state = state_from(initial, inspection)
        record = (picked, inspection["rejected"])
        estimates = predictions(models, legacy, before, state, ordinary, approval, record, query, name)
        exposure = "parserAlreadyObserved" if before[1] & (1 << query) else "parserNotReached"
        row = {"episode": episode, "transport": route(episode), "tool": grouped.TOOLS[kind], "cohort": name,
               "initial": initial, "inspection": inspection, "query": query, "queryExposure": exposure,
               "planSeal": seal, "predictions": estimates, "expectedGain": gain}
        if episode % 8 == 0:
            wrong = {**inspection, "rejected": 1 - inspection["rejected"]}
            try:
                changed = state_from(initial, wrong)
            except ValueError:
                rejected = True
                changed_prediction = None
            else:
                rejected = False
                changed_prediction = memory.probability(models["jointStage"], changed, query)
            correction = capture(picked, "inspection", 80)
            recovered = state_from(initial, correction)
            assert recovered == state and correction["rejected"] == inspection["rejected"]
            assert predictions(models, legacy, before, recovered, ordinary, approval, record, query, name) == estimates
            row["correction"] = correction
            row["contradictionRejected"] = rejected
            row["changedOnMisrecord"] = changed_prediction != estimates["jointStage"]
        rows.append(row)
    sealed = grouped.seal(rows)
    for row in rows:
        row["actual"] = receive(calls, row["episode"])(row["query"], "revised", 100)
    assert sealed == grouped.seal([{key: value for key, value in row.items() if key != "actual"} for row in rows])
    return {"run": EVALUATE, "release": release, "priorSha256": sha256(path.read_bytes()).hexdigest(),
            "forecastSeal": sealed, "summary": summary(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("train", "evaluate", "stdio"):
        modes.add_argument(f"--{mode}", action="store_true")
    modes.add_argument("--fit", type=Path)
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Stage-specific policy memory", structured=True, payload_model=StageRequest)
        return
    if args.fit:
        fit(args.fit, args.prior, args.release)
        return
    if args.audit:
        archived = load_archive(args.audit)
        calls = {role: (lambda request, role=role: provider(role, **request)) for role in TRANSPORTS}
        if archived["run"] == TRAIN:
            result = train_capture(calls, archived["release"])
        else:
            result = evaluate(args.prior, args.legacy, calls, archived["release"])
        assert json.loads(json.dumps(result)) == archived
        print(json.dumps({"policies": len(result["rows"]), "seal": result.get("evidenceSeal", result.get("forecastSeal"))},
                         sort_keys=True))
        return
    with (persistent_http_tool(publication=API, provider=partial(provider, "openapi"), endpoint=trial.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        calls = {"openapi": http, "mcp": mcp}
        result = train_capture(calls, args.release) if args.train else evaluate(args.prior, args.legacy, calls, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
