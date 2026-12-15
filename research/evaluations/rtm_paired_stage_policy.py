"""Learn residual parser dependencies from paired, signed physical inspections."""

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
import rtm_signed_stage_cause_diagnostic as signed
import rtm_stage_cause_diagnostic as trial
import rtm_staged_relation_prior as memory
import torch
from rtm_matched_route_revalidation import persistent_http_tool

DEVELOP, HELD = 596, 597
NAMESPACE = "rtm/597/paired-stage-heldout"
ARMS = ("pairedStage", "singleStageSameStructure", "singleStagePrior", "uniform", "heldReference")


def paired_features():
    _, base = memory.features()
    new = []
    for pairs in (geometry.EDGES, geometry.DIAGONALS):
        a, b = zip(*pairs, strict=True)
        left, right = memory.CELLS[:, a], memory.CELLS[:, b]
        correlation = (2 * left - 1) * (2 * right - 1)
        for visible in (left * right, np.abs(left - right)):
            new.append(visible @ correlation.T / len(pairs))
    return np.concatenate((base, np.stack(new, axis=-1)), axis=-1)


def eligible(row):
    first = row["inspection"]["request"]["profile"]
    if not row["initial"][first]["approval"]:
        return None
    options = [point for point, packet in enumerate(row["initial"]) if point != first and packet["approval"]]
    if not options:
        return None
    rng = Random(f"rtm/596/independent-pair/{row['episode']}")
    return first, rng.choice(options)


def develop(archive, calls, release):
    rows = []
    for row in archive["rows"]:
        sample = eligible(row)
        if sample is None:
            continue
        first, second = sample
        capture = stage.receive(calls, row["episode"])
        confirm = capture(first, "inspection", 64)
        assert confirm["rejected"] == row["inspection"]["rejected"]
        followup = capture(second, "inspection", 65)
        rows.append({"episode": row["episode"], "transport": row["transport"], "confirmed": confirm, "second": followup})
    return {"run": DEVELOP, "release": release, "singleInspectionSeal": archive["evidenceSeal"],
            "pairedSeal": grouped.seal(rows), "rows": rows}


def fit(archive, pairs, destination, release):
    independent = stage.verify_training(archive)
    assert pairs["run"] == DEVELOP and pairs["singleInspectionSeal"] == archive["evidenceSeal"]
    assert pairs["pairedSeal"] == grouped.seal(pairs["rows"])
    assert [row["episode"] for row in pairs["rows"]] == [row["episode"] for row in archive["rows"] if eligible(row)]
    paired = independent.copy()
    for row in pairs["rows"]:
        episode = row["episode"]
        original = archive["rows"][episode]
        first, second = eligible(original)
        assert row["transport"] == original["transport"]
        outcome = []
        for name, point, sequence in (("confirmed", first, 64), ("second", second, 65)):
            record = row[name]
            request = {"episode": episode, "profile": point, "phase": "inspection", "sequence": sequence}
            assert record == signed.verify_packet(row["transport"], request, record["packet"], namespace=stage.NAMESPACE)
            outcome.append(record["rejected"])
        assert outcome[0] == original["inspection"]["rejected"]
        approval, known, values = paired[episode]
        assert known & (1 << first) and not known & (1 << second)
        paired[episode] = approval, known | (1 << second), values | (outcome[1] << second)
    features = paired_features()
    result = {"run": DEVELOP, "fitRelease": release, "developmentPolicies": len(independent), "pairedPolicies": len(pairs["rows"]),
              "developmentSeal": archive["evidenceSeal"], "pairedSeal": pairs["pairedSeal"],
              "singleObservedCells": sum(known.bit_count() for _, known, _ in independent),
              "pairedObservedCells": sum(known.bit_count() for _, known, _ in paired),
              "single": memory.fit(features, independent), "paired": memory.fit(features, paired)}
    destination.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


@cache
def world(episode):
    panel, site = divmod(episode, geometry.PER_COHORT)
    group = geometry.COHORTS[panel]
    rng = Random(f"{NAMESPACE}/{episode}")
    policy = rng.choice(geometry.structure()[group]["held"])
    query = rng.randrange(4)
    return group, policy, site % len(grouped.TOOLS), query, tuple(rng.sample([p for p in range(4) if p != query], 3))


def summarize(rows):
    report = {}
    for group in ("all", *geometry.COHORTS, "parserNotReached", "parserAlreadyObserved"):
        same = [row for row in rows if group in ("all", row["cohort"], row["queryExposure"])]
        losses = {key: [((.5 if (p := row["predictions"][key]) is None else p) - row["actual"]["rejected"]) ** 2
                        for row in same] for key in ARMS}
        changes = {}
        for control in ARMS[1:]:
            delta = [a - b for a, b in zip(losses[control], losses["pairedStage"], strict=True)]
            changes[control] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        report[group] = {"policies": len(same), "brier": {key: mean(values) for key, values in losses.items()},
                         "pairedOver": changes}
    return report


def evaluate(prior, baseline, calls, release):
    fits = json.loads(prior.read_text())
    shapes = paired_features()
    distributions = {"pairedStage": memory.distribution(shapes, fits["paired"]),
                     "singleStageSameStructure": memory.distribution(shapes, fits["single"]),
                     "singleStagePrior": stage.distributions(baseline)["jointStage"], "uniform": np.full((16, 16), 1 / 16)}
    rows = []
    for episode in range(geometry.PER_COHORT * len(geometry.COHORTS)):
        name, _, kind, query, candidates = world(episode)
        role = stage.route(episode)
        capture = partial(signed.take, calls[role], role, episode, namespace=NAMESPACE)
        initial = [capture(point, "initial", point) for point in range(4)]
        before = stage.state_from(initial)
        point = next((point for point in candidates if not before[1] & (1 << point)), candidates[0])
        seal = grouped.seal({"initial": initial, "inspectionPoint": point, "query": query})
        inspection = capture(point, "inspection", 32)
        state = stage.state_from(initial, inspection)
        estimates = {label: memory.probability(weights, state, query) for label, weights in distributions.items()}
        oracle = np.isin(geometry.WORDS, geometry.structure()[name]["held"]).astype(float)
        estimates["heldReference"] = trial.revised(oracle, [packet["rejected"] for packet in initial],
                                                    (point, inspection["rejected"]), query,
                                                    stages=[packet["approval"] for packet in initial])
        row = {"episode": episode, "transport": role, "tool": grouped.TOOLS[kind], "cohort": name, "query": query,
               "queryExposure": "parserAlreadyObserved" if before[1] & (1 << query) else "parserNotReached",
               "planSeal": seal, "initial": initial, "inspection": inspection, "predictions": estimates}
        if episode % 8 == 0:
            correction = capture(point, "inspection", 80)
            repaired = stage.state_from(initial, correction)
            assert correction["rejected"] == inspection["rejected"] and repaired == state
            assert all(memory.probability(weights, repaired, query) == estimates[label]
                       for label, weights in distributions.items())
            row["correction"] = correction
        rows.append(row)
    sealed = grouped.seal(rows)
    for row in rows:
        role = row["transport"]
        row["actual"] = signed.take(calls[role], role, row["episode"], row["query"], "revised", 100, namespace=NAMESPACE)
    assert sealed == grouped.seal([{key: value for key, value in row.items() if key != "actual"} for row in rows])
    return {"run": HELD, "release": release, "priorSha256": sha256(prior.read_bytes()).hexdigest(),
            "forecastSeal": sealed, "summary": summarize(rows), "rows": rows}


def serve(mode, args):
    native = stage.provider if mode == "develop" else partial(signed.provider, case_world=world, namespace=NAMESPACE)
    if args.stdio:
        grouped.stdio(partial(native, "mcp"), name="Paired parser diagnosis", structured=True, payload_model=stage.StageRequest)
        return

    def run(calls, release):
        if mode == "develop":
            return develop(stage.load_archive(args.training), calls, release)
        return evaluate(args.prior, args.baseline, calls, release)

    if args.audit:
        archive = stage.load_archive(args.audit)
        calls = {role: (lambda request, role=role: native(role, **request)) for role in stage.TRANSPORTS}
        recovered = run(calls, archive["release"])
        assert json.loads(json.dumps(recovered)) == archive
        print(json.dumps({"policies": len(recovered["rows"]), "seal": recovered.get("pairedSeal", recovered.get("forecastSeal"))},
                         sort_keys=True))
        return
    with (persistent_http_tool(publication=stage.API, provider=partial(native, "openapi"), endpoint=trial.ROUTE) as http,
          grouped.mcp_tool(__file__, arguments=("--mode", mode), structured=True) as mcp):
        result = run({"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("develop", "held"))
    parser.add_argument("--training", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--release")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--stdio", action="store_true")
    options.add_argument("--audit", type=Path)
    options.add_argument("--fit", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.fit:
        fit(stage.load_archive(args.training), stage.load_archive(args.fit), args.prior, args.release)
    else:
        if args.mode is None:
            parser.error("Expected an execution mode.")
        serve(args.mode, args)


if __name__ == "__main__":
    main()
