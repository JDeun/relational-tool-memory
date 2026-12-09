import argparse
import json
from dataclasses import replace
from pathlib import Path
import random
from statistics import median
from time import monotonic, perf_counter_ns

from track_b_role_readout import slot_fixture
from track_b_slot_correction_cost import Edit, Reader, SIZES, edits, prepared, scan, sum_roles
from two_mode_factorized import verify_or_print


METHODS = ("slotDelta", "slotRollup", "directDelta")
INTERVALS = (1, 8)


def timing_summary(samples, count):
    assert all(len(samples[method]) == 9 and min(samples[method]) > 0 for method in METHODS)
    elapsed = {method: median(samples[method]) for method in METHODS}
    return {"medianMicroseconds": {method: time / (1000 * count) for method, time in elapsed.items()},
            "deltaReduction": 1 - elapsed["slotRollup"] / elapsed["slotDelta"],
            "directRatio": elapsed["slotRollup"] / elapsed["directDelta"]}


def benchmark(open_reader, events, size, interval):
    def timed(method):
        reader = open_reader(method)
        started = perf_counter_ns()
        if interval == 1:
            for edit in events:
                reader.correct(edit)
                reader.predict()
        else:
            for i, edit in enumerate(events, 1):
                reader.correct(edit)
                if i % interval == 0:
                    reader.predict()
        return perf_counter_ns() - started

    for method in METHODS:
        timed(method)
    rng = random.Random(10500 + size + interval)
    result = {method: [] for method in METHODS}
    for _ in range(9):
        order = list(METHODS)
        rng.shuffle(order)
        for method in order:
            result[method].append(timed(method))
    return result


def check_size(size, source, recorded):
    rows, slots, _, _, weighted, raw, _ = prepared(size, source)
    labels = [row["y"] // 4 for row in rows]
    events = edits(size, labels)

    def open_reader(method):
        return Reader(size, raw if method == "directDelta" else weighted, labels, method,
                      1 if method == "directDelta" else len(slots))

    delta, rollup, direct = (open_reader(method) for method in METHODS)
    readers = (delta, rollup, direct)

    def verify_states():
        assert rollup.state() == delta.state()
        assert rollup.role_totals == sum_roles(delta.state())
        assert rollup.predict() == delta.predict()
        assert direct.state() == scan(raw, delta.outcomes, 8)

    def immutable_values(reader):
        cached = None if reader.role_totals is None else tuple(reader.role_totals)
        return tuple(reader.state()), cached, reader.predict()

    start = [immutable_values(reader) for reader in readers]
    verify_states()
    for edit in events:
        assert all(reader.correct(edit) == "CORRECTED" for reader in readers)
        verify_states()
    last = events[-1]
    changed_row = max(range(size), key=delta.revisions.__getitem__)
    current = delta.revisions[changed_row]
    for reader in readers:
        before = immutable_values(reader), tuple(reader.outcomes), tuple(reader.revisions)
        assert reader.correct(last) == "EXISTING"
        assert reader.correct(replace(last, outcome=last.outcome ^ 1)) == "STALE"
        assert reader.correct(Edit(size, changed_row, 0, 1, 0)) == "STALE"
        assert reader.correct(Edit(size + 1, changed_row, current, current + 1, 0)) == "REJECTED"
        assert reader.correct(Edit(size, changed_row, current, current + 2, 0)) == "REJECTED"
        assert before == (immutable_values(reader), tuple(reader.outcomes), tuple(reader.revisions))
    for edit in reversed(events):
        current = delta.revisions[edit.row]
        undo = Edit(size, edit.row, current, current + 1, delta.outcomes[edit.row] ^ 1)
        assert all(reader.correct(undo) == "CORRECTED" for reader in readers)
        verify_states()
    assert start == [immutable_values(reader) for reader in readers]

    workloads = []
    for interval in INTERVALS:
        samples = recorded.get(interval) if recorded else benchmark(open_reader, events, size, interval)
        workloads.append({"readInterval": interval, "samplesNs": samples, **timing_summary(samples, len(events))})
    return {"rows": size, "slots": len(slots), "corrections": len(events), "extraRoleBins": len(rollup.role_totals),
            "slotWritesPerCorrection": 2, "rollupWritesPerCorrection": 4, "workloads": workloads}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    started = monotonic()
    fixture = slot_fixture()
    archived = json.loads(args.verify.read_text()) if args.verify else None
    measurements = ({row["rows"]: {work["readInterval"]: work["samplesNs"] for work in row["workloads"]}
                     for row in archived["sizes"]} if archived else {})
    sizes = [check_size(size, fixture, measurements.get(size)) for size in SIZES]
    keep = all(work["deltaReduction"] >= 0.25 and work["directRatio"] <= 1.20
               for row in sizes if row["rows"] >= 64 for work in row["workloads"] if work["readInterval"] == 1)
    report = {"run": "105", "keepRollup": keep, "sizes": sizes}
    if archived and "timingReplication" in archived:
        repeats = archived["timingReplication"]
        assert [row["rows"] for row in repeats] == list(SIZES)
        report["timingReplication"] = [
            {"rows": original["rows"], "workloads": [
                {"readInterval": work["readInterval"], "samplesNs": work["samplesNs"],
                 **timing_summary(work["samplesNs"], original["corrections"])} for work in repeat["workloads"]]}
            for repeat, original in zip(repeats, sizes, strict=True)
        ]
    assert monotonic() - started <= 120
    verify_or_print(report, args.verify)


if __name__ == "__main__":
    main()
