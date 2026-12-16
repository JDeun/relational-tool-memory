"""Measure the cost of recomputing masked request identities during qualification."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import rtm_model.request_condition as conditions
from rtm_model.discovery import Evidence
from rtm_schema_compound_condition import declaration
from rtm_schema_joint_readout import CUBE_ALIASES, CUBE_CHANNELS, PATHS

COUNTS = (64, 600, 1800)
REPEATS = 31


def assembly(role, trial):
    (scope, rows, _), schema = declaration(role)
    approved = scope["points"]
    points = [schema.measure(**request) for request in approved]
    active = [index for index, row in enumerate(rows) if row["bad"]]
    profiles = [CUBE_ALIASES[role].index(row["profile"]) for row in rows]
    columns = {name: [(profile >> bit) & 1 for profile in profiles]
               for name, bit in zip(CUBE_CHANNELS[role], (2, 1, 0), strict=True)}
    inputs = ("value", "request", *PATHS[role][1])
    candidates = conditions.condition_candidates(points, active, compound=True)
    observations = [(f"seed-{point}", Evidence(int(point), outcome)) for point, outcome in trial["initial"].items()]
    for probe in trial["probes"]:
        event = probe["event"]
        observations.append((event["event_id"], Evidence(event["point"], event["rejected"], "intervention")))
    return points, inputs, columns, approved, candidates, observations


def sample(role, trial, withdrawn):
    points, inputs, columns, approved, candidates, original = assembly(role, trial)
    original_grid = conditions.RequestConditionGrid(points, inputs, columns, original, approved, candidates=candidates)
    complete, _ = original_grid.qualify(lambda identities: {identity: identity for identity in identities})
    assert complete is not None
    fields = complete[0].guard_fields()
    now = perf_counter_ns()
    cached = {(id(request), field): conditions.guard_identity(request, field)
              for point, request in enumerate(approved) if point in original_grid.profiles for field in fields}
    preparation_ms = (perf_counter_ns() - now) / 1e6

    def cached_identity(request, field):
        return cached[id(request), field]

    def qualify(grid, origins):
        started = perf_counter_ns()
        result = grid.qualify(origins)
        return result, (perf_counter_ns() - started) / 1e6

    measurements = {}
    for count in COUNTS:
        extra = []
        for index in range(count - len(original)):
            item = original[index % len(original)][1]
            extra.append((f"repeat-{index}", Evidence(item.point, item.rejected)))
        records = original + extra
        sources = {identity: identity for identity, _ in records}

        def read_sources(identities):
            return {identity: sources[identity] for identity in identities}

        builds, baseline, candidate = [], [], []
        for repeat in range(REPEATS):
            before = perf_counter_ns()
            grid = conditions.RequestConditionGrid(points, inputs, columns, records, approved, candidates=candidates)
            builds.append((perf_counter_ns() - before) / 1e6)
            # Leave the patch context and its setup overhead outside the timing.
            counts = (baseline, candidate) if repeat % 2 == 0 else (candidate, baseline)
            for values in counts:
                if values is candidate:
                    with patch.object(conditions, "guard_identity", cached_identity):
                        result, elapsed = qualify(grid, read_sources)
                else:
                    result, elapsed = qualify(grid, read_sources)
                assert result == (complete, None)
                values.append(elapsed)
        original_ms, cached_ms = median(baseline), median(candidate)
        measurements[count] = {"buildMedianMs": median(builds), "currentMedianMs": original_ms, "cachedMedianMs": cached_ms,
                               "reduction": 1 - cached_ms / original_ms}

    missing = [(identity, event) for identity, event in original if identity not in withdrawn]
    partial = conditions.RequestConditionGrid(points, inputs, columns, missing, approved, candidates=candidates)
    for grid, sources in ((original_grid, lambda ids: dict.fromkeys(ids, "shared")),
                          (partial, lambda ids: {identity: identity for identity in ids})):
        current = grid.qualify(sources)
        assert current[0] is None
        with patch.object(conditions, "guard_identity", cached_identity):
            assert grid.qualify(sources) == current
    return {"preparationMs": preparation_ms, "sameQualificationAndRepair": True,
            "maskedRequests": len(cached), "observations": measurements}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--host", choices=("mac", "gb10"), required=True)
    args = parser.parse_args()
    with gzip.open(args.archive, "rt") as handle:
        physical = json.load(handle)[args.host]
    reports = {role: sample(role, trial, set(physical["repair"]["withdrawn"]) if role == "http" else
                            {probe["event"]["event_id"] for probe in trial["probes"]})
               for role, trial in physical["trials"].items()}
    print(json.dumps({"run": 653, "host": args.host, "repeats": REPEATS, "scopes": reports,
                      "admitToProductTrial": all(report["observations"][1800]["reduction"] >= .25
                                                  for report in reports.values())}, indent=2, sort_keys=True))
