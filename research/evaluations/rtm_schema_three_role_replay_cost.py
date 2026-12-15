"""Isolate replay and receipt-source lookup costs as a verified grid ages."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from rtm_model.schema_memory import SchemaRTM
from rtm_model.schema_relation import RelationProjection
from rtm_schema_joint_readout import CUBE_CHANNELS, declaration
from rtm_service.ledger import Ledger, canonical
from test_schema_journal import FakeReader


SIZES = (16, 360, 1080, 1800)
REPEATS = 32


class Reader(FakeReader):
    def decode_joint_hypothesis_forecast(self, descriptor, masses):
        return sum(masses[1::2])


def run(release):
    (case, _, payloads), schema = declaration("http", cube=True)
    points = [schema.measure(payload, context={}) for payload in payloads]
    names = CUBE_CHANNELS["http"]
    channels = {name: [(index // 12 >> bit) & 1 for index in range(len(points))]
                for bit, name in enumerate(reversed(names))}
    identities = [f"{index:064x}" for index in range(len(points))]
    model = SchemaRTM(Reader(), "replay-cost", points, compound=True,
                      relation_projection=RelationProjection.load(case["relation_projection"]),
                      hypothesis_prior=case["hypothesis_prior"], request_identities=identities,
                      instrumentation=case["instrumentation"], bind_policy_version=True,
                      require_versioned_measurements=True, require_execution_receipts=True,
                      joint_hypothesis_readout=True, adaptive_joint_probes=True,
                      require_complete_joint_grid=True, three_role_joint_readout=True)
    evidence, events = [], []
    for ordinal in range(max(SIZES)):
        profile = ordinal % 8
        point = 6 + 12 * profile
        identity = f"event-{ordinal}"
        intervention = ordinal < 8 and profile not in (0, 5)
        evidence.append([identity, {"point": point, "rejected": (188 >> profile) & 1,
                                    "kind": "intervention" if intervention else "observation"}])
        request = canonical({"source": f"origin-{ordinal}", "event_id": identity,
                             "type": "probe" if intervention else "observe"})
        events.append(("replay-cost", ordinal + 1, identity, sha256(request.encode()).hexdigest(), request))
    query = 91
    instruments = {name: values[query] for name, values in channels.items()}
    expected = (188 >> (query // 12)) & 1
    results = []
    with TemporaryDirectory(prefix="rtm-replay-cost-") as root:
        ledger = Ledger(Path(root) / "sources.sqlite")
        ledger.create_snapshots({"replay-cost": model.snapshot()})
        with ledger.connect(write=True) as db:
            db.executemany("INSERT INTO events(name, revision, event_id, digest, payload) VALUES (?, ?, ?, ?, ?)", events)
        for size in SIZES:
            serialized = canonical(model.fresh_projection(evidence[:size], measurements=channels).snapshot())
            replay, first, repeat, source_times = [], [], [], []
            source_total = 0.

            def read_sources(ids):
                nonlocal source_total
                start = perf_counter()
                sources = ledger.receipt_sources("replay-cost", size, ids)
                source_total += (perf_counter() - start) * 1000
                return sources

            for index in range(REPEATS + 1):
                start = perf_counter()
                memory = model.replay(json.loads(serialized))
                published = perf_counter()
                source_total = 0.
                result = memory.hypothesis_forecast(points[query], instruments, identities[query], read_sources)
                read = perf_counter()
                assert result["probability"] == expected
                assert memory.hypothesis_forecast(points[query], instruments, identities[query], read_sources) == result
                completed = perf_counter()
                if index:
                    replay.append((published - start) * 1000)
                    first.append((read - published) * 1000)
                    repeat.append((completed - read) * 1000)
                    source_times.append(source_total)
            results.append({"evidence": size, "snapshotBytes": len(serialized), "replayMedianMs": median(replay),
                            "firstForecastMedianMs": median(first), "sourceLookupMedianMs": median(source_times),
                            "sameRevisionForecastMedianMs": median(repeat)})
    return {"release": release, "repeats": REPEATS, "fixture": "one verified cube with repeated observations and a fixed decoder",
            "rows": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.release), indent=2, sort_keys=True))
