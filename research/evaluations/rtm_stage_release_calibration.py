"""Recalibrate shifted parser relations from signed executions on peer tools."""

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
import rtm_learned_staged_policy as stage
import rtm_paired_stage_policy as paired
import rtm_signed_stage_cause_diagnostic as signed
import rtm_stage_cause_diagnostic as trial
import rtm_staged_relation_prior as memory
import torch
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 599
NAMESPACE = "rtm/599/signed-release-calibration"
PER_GROUP = 64
CALIBRATION_CASES = PER_GROUP * len(geometry.COHORTS)
ARMS = ("recalibrated", "targetOnly", "sourcePaired", "uniform", "directEmpirical")
PANELS = ("knownPolicyStructure", "newPolicyStructure")


@cache
def partition(cohort):
    pool = geometry.structure()[cohort]["held"]
    signatures = sorted({geometry.orbit(word) for word in pool},
                        key=lambda word: sha256(f"{NAMESPACE}/structure/{word}".encode()).digest())
    unseen = set(signatures[::3])
    familiar = tuple(word for word in pool if geometry.orbit(word) not in unseen)
    novel = tuple(word for word in pool if geometry.orbit(word) in unseen)
    assert familiar and novel
    return familiar, novel


@cache
def world(episode):
    panel, index = divmod(episode, CALIBRATION_CASES)
    cohort_index, site = divmod(index, PER_GROUP)
    cohort = geometry.COHORTS[cohort_index]
    rng = Random(f"{NAMESPACE}/{'calibration' if not panel else PANELS[panel - 1]}/{index}")
    word = rng.choice(partition(cohort)[int(panel == 2)])
    query = rng.randrange(4)
    kind = site % 3 if not panel else 3
    return cohort, word, kind, query, rng.sample([point for point in range(4) if point != query], 3)


def receive(calls, episode):
    role = stage.route(episode)
    return partial(signed.take, calls[role], role, episode, namespace=NAMESPACE)


def calibrate(calls, release):
    rows = []
    for episode in range(CALIBRATION_CASES):
        capture = receive(calls, episode)
        initial = [capture(point, "initial", point) for point in range(4)]
        diagnostics = [capture(point, "inspection", 32 + point) for point in range(4)]
        rows.append({"episode": episode, "transport": stage.route(episode), "tool": grouped.TOOLS[world(episode)[2]],
                     "initial": initial, "diagnostics": diagnostics})
    return {"run": RUN, "mode": "calibration", "release": release, "evidenceSeal": grouped.seal(rows), "rows": rows}


def verify_calibration(archive):
    assert archive["run"] == RUN and archive["mode"] == "calibration"
    assert grouped.seal(archive["rows"]) == archive["evidenceSeal"]
    assert len(archive["rows"]) == CALIBRATION_CASES
    states = []
    for episode, row in enumerate(archive["rows"]):
        role = stage.route(episode)
        assert row["episode"] == episode and row["transport"] == role and row["tool"] == grouped.TOOLS[world(episode)[2]]
        for key, phase, offset in (("initial", "initial", 0), ("diagnostics", "inspection", 32)):
            assert len(row[key]) == 4
            for point, record in enumerate(row[key]):
                request = {"episode": episode, "profile": point, "phase": phase, "sequence": offset + point}
                assert record == signed.verify_packet(role, request, record["packet"], namespace=NAMESPACE)
        gate, known, values = stage.state_from(row["initial"])
        parser = sum(row["diagnostics"][point]["rejected"] << point for point in range(4))
        assert parser & known == values
        states.append((gate, 15, parser))
    return states


def empirical_counts(states):
    counts = np.zeros((16, 16))
    for gate, _, parser in states:
        for order in ((0, 1, 2, 3), (0, 2, 1, 3)):
            for flip in range(4):
                points = [point ^ flip for point in order]
                a, p = (sum(((mask >> point) & 1) << index for index, point in enumerate(points))
                        for mask in (gate, parser))
                counts[a, p] += 1 / 8
    return counts


def source_distribution(path, features):
    return memory.distribution(features, json.loads(path.read_text())["paired"])


def fit(archive, source, path, release):
    states = verify_calibration(archive)
    features = paired.paired_features()
    base = source_distribution(source, features)
    counts = empirical_counts(states) + .5
    record = {"run": RUN, "fitRelease": release, "evidenceSeal": archive["evidenceSeal"],
              "sourceSha256": sha256(source.read_bytes()).hexdigest(), "calibrationCases": len(states),
              "targetOnly": memory.fit(features, states), "recalibrated": memory.fit(features, states, base=base),
              "directEmpirical": (counts / counts.sum(axis=-1, keepdims=True)).tolist()}
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def distributions(path, source):
    record = json.loads(path.read_text())
    assert record["sourceSha256"] == sha256(source.read_bytes()).hexdigest()
    features = paired.paired_features()
    base = source_distribution(source, features)
    return {"recalibrated": memory.distribution(features, record["recalibrated"], base=base),
            "targetOnly": memory.distribution(features, record["targetOnly"]), "sourcePaired": base,
            "uniform": np.full((16, 16), 1 / 16), "directEmpirical": np.asarray(record["directEmpirical"])}


def summarize(rows, *, arms=ARMS, tools=()):
    axes = [(panel, exposure) for panel in ("all", *PANELS) for exposure in ("all", "masked")]
    axes += [(key, "all") for key in (*geometry.COHORTS, *tools)]
    result = {}
    for key, exposure in axes:
        selected = [row for row in rows if key in ("all", row["panel"], row["cohort"], row["tool"])
                    and (exposure == "all" or row["masked"])]
        losses = {arm: [(row["probabilities"][arm] - row["actual"]["rejected"]) ** 2 for row in selected]
                  for arm in arms}
        deltas = {arm: [control - candidate for control, candidate in zip(losses[arm], losses[arms[0]], strict=True)]
                  for arm in arms[1:]}
        result[f"{key}/{exposure}"] = {"cases": len(selected), "brier": {arm: mean(losses[arm]) for arm in arms},
                                         "gain": {arm: [mean(delta), grouped.confidence_interval(delta)]
                                                  for arm, delta in deltas.items()}}
    return result


def forecast_and_score(models, cases, capture_for, *, correction_due=lambda episode: episode % 8 == 0,
                       correction_tolerance=0.):
    candidate = next(iter(models))
    rows = []
    for episode, panel, cohort, tool, query, choices in cases:
        capture = capture_for(episode)
        initial = [capture(point, "initial", point) for point in range(4)]
        before = stage.state_from(initial)
        point = next((point for point in choices if not before[1] & (1 << point)), choices[0])
        seal = grouped.seal({"initial": initial, "inspectionPoint": point, "query": query})
        witness = capture(point, "inspection", 32)
        state = stage.state_from(initial, witness)
        estimates = {arm: memory.probability(prior, state, query) for arm, prior in models.items()}
        row = {"episode": episode, "cohort": cohort, "tool": tool, "transport": stage.route(episode),
               "panel": panel, "query": query,
               "masked": not bool(before[1] & (1 << query)), "initial": initial, "inspection": witness,
               "planSeal": seal, "probabilities": estimates}
        if correction_due(episode):
            changed = {**witness, "rejected": 1 - witness["rejected"]}
            try:
                mistaken = stage.state_from(initial, changed)
            except ValueError:
                row["contradictionRejected"] = True
            else:
                erroneous = memory.probability(models[candidate], mistaken, query)
                row["predictionChanged"] = abs(erroneous - estimates[candidate]) > correction_tolerance
            correction = capture(point, "inspection", 80)
            repaired = stage.state_from(initial, correction)
            assert repaired == state
            assert all(memory.probability(prior, repaired, query) == estimates[arm] for arm, prior in models.items())
            row["correction"] = correction
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        row["actual"] = capture_for(row["episode"])(row["query"], "revised", 100)
    assert seal == grouped.seal([{key: value for key, value in row.items() if key != "actual"} for row in rows])
    return rows, seal


def evaluate(path, source, calls, release):
    def cases():
        for episode in range(CALIBRATION_CASES, 3 * CALIBRATION_CASES):
            cohort, _, kind, query, choices = world(episode)
            yield episode, PANELS[episode // CALIBRATION_CASES - 1], cohort, grouped.TOOLS[kind], query, choices

    rows, seal = forecast_and_score(distributions(path, source), cases(), partial(receive, calls))
    return {"run": RUN, "mode": "held", "release": release, "calibratorSha256": sha256(path.read_bytes()).hexdigest(),
            "forecastSeal": seal, "summary": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("calibration", "held"))
    operations = parser.add_mutually_exclusive_group()
    operations.add_argument("--fit", type=Path)
    operations.add_argument("--audit", type=Path)
    operations.add_argument("--stdio", action="store_true")
    parser.add_argument("--calibrator", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.fit:
        fit(stage.load_archive(args.fit), args.source, args.calibrator, args.release)
        return
    native = partial(signed.provider, case_world=world, namespace=NAMESPACE)
    if args.stdio:
        grouped.stdio(partial(native, "mcp"), name="Stage release calibration", structured=True, payload_model=stage.StageRequest)
        return
    if args.mode is None:
        parser.error("Expected --mode for capture or audit.")
    execute = calibrate if args.mode == "calibration" else partial(evaluate, args.calibrator, args.source)
    if args.audit:
        archive = stage.load_archive(args.audit)
        calls = {role: (lambda request, role=role: native(role, **request)) for role in stage.TRANSPORTS}
        replay = execute(calls, archive["release"])
        assert json.loads(json.dumps(replay)) == archive
        print(json.dumps({"rows": len(replay["rows"]), "seal": replay.get("evidenceSeal", replay.get("forecastSeal"))}))
        return
    with (persistent_http_tool(publication=stage.API, provider=partial(native, "openapi"), endpoint=trial.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = execute({"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
