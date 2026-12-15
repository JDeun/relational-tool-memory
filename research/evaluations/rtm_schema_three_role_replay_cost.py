"""Isolate replay and receipt-source lookup costs as a verified grid ages."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from rtm_schema_joint_readout import CUBE_CHANNELS, declaration
from test_schema_journal import FakeReader

from rtm_model.schema_memory import SchemaRTM
from rtm_model.schema_relation import RelationProjection
from rtm_service.ledger import Ledger, canonical

SIZES = (16, 360, 1080, 1800)
REPEATS = 32


class Reader(FakeReader):
    def decode_joint_hypothesis_forecast(self, descriptor, masses):
        return sum(masses[1::2])


def run(release, *, request_conditions=False, workdir=None):
    replicas = 8 if request_conditions else 6
    (case, _, payloads), schema = declaration("http", cube=True, replicas=replicas)
    points = [schema.measure(payload, context={}) for payload in payloads]
    names = CUBE_CHANNELS["http"]
    stride = 2 * replicas
    channels = {name: [(index // stride >> bit) & 1 for index in range(len(points))]
                for bit, name in enumerate(reversed(names))}
    identities = [f"{index:064x}" for index in range(len(points))]
    model = SchemaRTM(Reader(), "replay-cost", points, compound=True,
                      relation_projection=RelationProjection.load(case["relation_projection"]),
                      hypothesis_prior=case["hypothesis_prior"], request_identities=identities,
                      instrumentation=case["instrumentation"], bind_policy_version=True,
                      require_versioned_measurements=True, require_execution_receipts=True,
                      joint_hypothesis_readout=True, adaptive_joint_probes=True,
                      require_complete_joint_grid=True, three_role_joint_readout=True,
                      discover_request_condition=request_conditions, condition_requests=case["points"])
    sizes = (32, *SIZES[1:]) if request_conditions else SIZES
    active_points = [stride * profile + replicas for profile in range(8)]
    if request_conditions:
        active_points += [point + 4 for point in active_points] + [active_points[-1] + 3]

    def outcome(point):
        profile, replica = divmod(point, stride)
        flip = request_conditions and replica - replicas >= 4 and profile == 7
        return ((188 >> profile) & 1) ^ flip

    evidence, events = [], []
    for ordinal in range(max(sizes)):
        point = active_points[ordinal % len(active_points)]
        identity = f"event-{ordinal}"
        intervention = (ordinal < len(active_points) if request_conditions else ordinal < 8 and ordinal % 8 not in (0, 5))
        evidence.append([identity, {"point": point, "rejected": outcome(point),
                                    "kind": "intervention" if intervention else "observation"}])
        request = canonical({"source": f"origin-{ordinal}", "event_id": identity,
                             "type": "probe" if intervention else "observe"})
        events.append(("replay-cost", ordinal + 1, identity, sha256(request.encode()).hexdigest(), request))
    query = 126 if request_conditions else 91
    instruments = {name: values[query] for name, values in channels.items()}
    expected = outcome(query)
    results = []
    with TemporaryDirectory(prefix="rtm-replay-cost-", dir=workdir) as root:
        ledger = Ledger(Path(root) / "sources.sqlite")
        ledger.create_snapshots({"replay-cost": model.snapshot()})
        with ledger.connect(write=True) as db:
            db.executemany("INSERT INTO events(name, revision, event_id, digest, payload) VALUES (?, ?, ?, ?, ?)", events)
        for size in sizes:
            serialized = canonical(model.fresh_projection(evidence[:size], measurements=channels).snapshot())
            replay, grids, first, repeat, source_times = [], [], [], [], []
            source_total = 0.

            def read_sources(ids, revision=size):
                nonlocal source_total
                start = perf_counter()
                sources = ledger.receipt_sources("replay-cost", revision, ids)
                source_total += (perf_counter() - start) * 1000
                return sources

            for index in range(REPEATS + 1):
                start = perf_counter()
                memory = model.replay(json.loads(serialized))
                published = perf_counter()
                if request_conditions:
                    assert memory._condition_grid().complete_tables() is not None
                grid_ready = perf_counter()
                source_total = 0.
                result = memory.hypothesis_forecast(points[query], instruments, identities[query], read_sources)
                read = perf_counter()
                assert result["probability"] == expected
                if request_conditions:
                    assert result["request_condition"] == {"path": ["tests", "serial"], "operator": "<", "threshold": 4}
                assert memory.hypothesis_forecast(points[query], instruments, identities[query], read_sources) == result
                completed = perf_counter()
                if index:
                    replay.append((published - start) * 1000)
                    grids.append((grid_ready - published) * 1000)
                    first.append((read - (grid_ready if request_conditions else published)) * 1000)
                    repeat.append((completed - read) * 1000)
                    source_times.append(source_total)
            results.append({"evidence": size, "snapshotBytes": len(serialized), "replayMedianMs": median(replay),
                            "firstForecastMedianMs": median(first), "sourceLookupMedianMs": median(source_times),
                            "sameRevisionForecastMedianMs": median(repeat)})
            if request_conditions:
                results[-1]["conditionGridMedianMs"] = median(grids)
                below = query - 4
                reading = {name: values[below] for name, values in channels.items()}
                assert memory.hypothesis_forecast(points[below], reading, identities[below], read_sources)["probability"] == outcome(below)
    if request_conditions:
        return {"run": 642, "release": release, "repeats": REPEATS,
                "fixture": "request-conditioned cubes with repeated observations and a fixed decoder", "rows": results}
    return {"release": release, "repeats": REPEATS, "fixture": "one verified cube with repeated observations and a fixed decoder",
            "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True)
    parser.add_argument("--request-conditions", action="store_true")
    parser.add_argument("--workdir", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.release, request_conditions=args.request_conditions, workdir=args.workdir),
                     indent=2, sort_keys=True))
