"""Exercise extrapolation with real tool transports and an out-of-range rule shift."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
from random import Random
import sqlite3
from time import monotonic

from rtm_model.qwen import PersistentRTM
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload
from rtm_unlogged_conditions import brier, run
from rtm_unseen_schema_points import joint_masks, predicted, representatives


def offgrid(grid, queries, initial, execute, decoder):
    memory, used, _ = run(grid, initial, execute, budget=12)
    args = (memory.evidence, len(grid), len(queries), decoder)
    joint = joint_masks(grid, queries)
    return (predicted(joint, *args), predicted(representatives(joint, len(grid)), *args),
            len(used)-len(initial), memory.revision)


def scored(candidate, representative, actual):
    def arm(values):
        return {**brier(values, actual), "wrong": sum(value is not None and int(value >= .5) != observed
                                                    for value, observed in zip(values, actual, strict=True))}

    return {"joint": arm(candidate), "representative": arm(representative), "abstain": arm([None]*len(actual))}


def exercise(name, protocol, payload, decoder):
    with protocol() as (schema, execute, version):
        rows = list(product(range(6), range(6), (False, True)))
        rng = Random(f"rtm/296/{name}")
        rng.shuffle(rows)

        def held(point):
            size, quota, _ = point
            return size != quota and quota != 2 and (size+2*quota) % 4 == 1

        ordinary_grid = [point for point in rows if not held(point)]
        ordinary_holdout = [(*point, None) for point in rows if held(point)]
        ambiguous_holdout = [(size, limit, True, 2*size-limit) for size in range(6, 11)
                             for limit in (size-1, size+1)]

        def episode(grid_points, query_points, aliased):
            def measurements(point):
                size, quota, mode, proxy = point
                context = {"secondary_limit": proxy} if aliased else {}
                return schema.measure(payload(size, quota, mode, "declaration"), context=context)

            inputs = [measurements((*point, point[1])) for point in grid_points]
            heldout = [measurements(point) for point in query_points]
            assert set(map(lambda row: tuple(sorted(row.items())), inputs)).isdisjoint(
                tuple(sorted(row.items())) for row in heldout)

            def observe(index):
                return execute(payload(*grid_points[index], "approved-ingress"))

            initial = {i: observe(i) for i, (size, quota, mode) in enumerate(grid_points)
                       if quota == 2 and size != 2 and mode is False}
            candidate, first, acquired, revision = offgrid(inputs, heldout, initial, observe, decoder)
            assert acquired > 0 and revision == len(initial)+acquired
            actual = [execute(payload(*point[:3], "unseen-read-only")) for point in query_points]
            return {"approved_points": len(grid_points), "actual_interventions": acquired,
                    **scored(candidate, first, actual)}

        ordinary = episode(ordinary_grid, ordinary_holdout, False)
        ambiguous = episode(rows, ambiguous_holdout, True)
        return {"schema_sha256": schema.digest, "protocol_version": version, "ordinary": ordinary,
                "ambiguous": ambiguous}


def rule_shift(decoder):
    approved = list(product(range(6), range(6)))
    queries = [(size, size-2) for size in range(8, 13)]

    def measurements(point):
        return {"size": point[0], "quota": point[1]}

    grid, unmeasured = [measurements(point) for point in approved], [measurements(point) for point in queries]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE requests(body BLOB, quota INTEGER, CHECK(length(body)<=quota OR length(body)>=8))")

        def actual(point):
            try:
                db.execute("INSERT INTO requests VALUES (?, ?)", (bytes(point[0]), point[1]))
            except sqlite3.IntegrityError:
                return 1
            return 0

        initial = {i: actual(point) for i, point in enumerate(approved) if point[0] != 2 and point[1] == 2}
        result, first, acquired, _ = offgrid(grid, unmeasured, initial, lambda i: actual(approved[i]), decoder)
        outcomes = [actual(point) for point in queries]
    bounded = [value if all(min(point[key] for point in grid) <= query[key] <= max(point[key] for point in grid)
                            for key in query) else None for query, value in zip(unmeasured, result, strict=True)]
    return {"actual_interventions": acquired, "unbounded": scored(result, first, outcomes),
            "bounded": scored(bounded, bounded, outcomes)["joint"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="transport-boundary-296", warmup=False)
    decoder = model.decode_schema_outcomes()
    reports = {"openapi": exercise("openapi", http_endpoint, http_payload, decoder),
               "mcp": exercise("mcp", mcp_endpoint, mcp_payload, decoder)}
    changed = rule_shift(decoder)
    valid = all(row["ordinary"]["joint"]["covered"] >= row["ordinary"]["joint"]["queries"]*.5
                and row["ordinary"]["joint"]["wrong"] == 0 and row["ambiguous"]["joint"]["covered"] == 0
                for row in reports.values())
    boundary = changed["unbounded"]["joint"]["wrong"] > 0 and changed["bounded"]["covered"] == 0
    print(json.dumps({"run": 296, "decision": "bounded-product-candidate" if valid and boundary else "discard",
                      "seconds": monotonic()-started, "decoder": decoder, "transports": reports,
                      "rule_shift": changed, "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
