import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
from time import monotonic, perf_counter_ns

import torch

from rtm_forward import affine, features, slot_contributions
from track_b_role_readout import slot_fixture, slot_table
from two_mode_factorized import verify_or_print


METHODS = ("slotScan", "slotDelta", "directDelta")
SIZES = (4, 16, 64, 256)


@dataclass(frozen=True)
class Edit:
    layout: int
    row: int
    previous: int
    revision: int
    outcome: int


def scan(entries, labels, length):
    totals = [0] * length
    for (offset, weight), outcome in zip(entries, labels, strict=True):
        totals[offset + outcome] += weight
    return totals


def sum_roles(totals):
    return [sum(totals[i::8]) for i in range(8)]


class Reader:
    def __init__(self, layout, entries, labels, method, slots):
        self.layout = layout
        self.entries = entries
        self.outcomes = list(labels)
        self.revisions = [0] * len(labels)
        self.slots = slots
        self.totals = None if method == "slotScan" else scan(entries, labels, 8 * slots)
        self.role_totals = sum_roles(self.totals) if method == "slotRollup" else None

    def correct(self, edit):
        if (edit.layout != self.layout or not 0 <= edit.row < len(self.outcomes) or
                edit.outcome not in (0, 1) or edit.previous < 0 or edit.revision != edit.previous + 1):
            return "REJECTED"
        latest, old = self.revisions[edit.row], self.outcomes[edit.row]
        if edit.revision == latest and edit.outcome == old:
            return "EXISTING"
        if edit.previous != latest:
            return "STALE"
        if self.totals is not None:
            offset, mass = self.entries[edit.row]
            self.totals[offset + old] -= mass
            self.totals[offset + edit.outcome] += mass
            if self.role_totals is not None:
                role = offset % 8
                self.role_totals[role + old] -= mass
                self.role_totals[role + edit.outcome] += mass
        self.revisions[edit.row] = edit.revision
        self.outcomes[edit.row] = edit.outcome
        return "CORRECTED"

    def state(self):
        return scan(self.entries, self.outcomes, 8 * self.slots) if self.totals is None else self.totals

    def predict(self):
        stats = self.state()
        if self.slots == 1:
            combined = stats
        else:
            combined = self.role_totals if self.role_totals is not None else sum_roles(stats)
        signed = [(combined[i + 1] - combined[i]) / (combined[i] + combined[i + 1]) for i in range(0, 8, 2)]
        fail0 = 1 / (1 + math.exp(-0.5 * (signed[0] - signed[1])))
        fail1 = 1 / (1 + math.exp(-0.5 * (signed[2] - signed[3])))
        return tuple(0.00485 + 0.99 * (1 - success0 * success1)
                     for success0 in (1 - fail0, fail0) for success1 in (1 - fail1, fail1))


def prepared(size, source):
    case = next(case for case in source["cases"] if case["seed"] == 23)
    bank = case["banks"][0]["clean"]
    roles = bank["rows"]
    owners = {revision: i for i, slot in enumerate(bank["slots"]) for revision in slot["members"]}
    slots = [{"members": []} for _ in bank["slots"]]
    rows, raw, owners_by_row = [], [], []
    for i in range(size):
        template = roles[i % 4]
        owner = owners[template["revision"]]
        address = f"obs-{i}"
        draw = hashlib.sha256(f"rtm/slot-correction/104/{size}/initial/{i}".encode()).digest()
        rows.append({**template, "capture": address, "revision": address, "cluster": address, "g": address, "y": 4 * (draw[0] & 1)})
        slots[owner]["members"].append(address)
        role = 2 * (template["x"][0] - 2) + template["x"][1] - 2
        raw.append((2 * role, 1))
        owners_by_row.append(owner)

    sizes = source["shapes"]
    params = torch.tensor(case["params"], dtype=torch.float64)
    weights = dict(zip((name for name, _ in sizes), params.split([count for _, count in sizes]), strict=True))
    constants = source["constants"]
    table = weights["emb"].reshape(constants["J"], constants["V"][0], constants["d"])
    embedding, _, x = features(table, torch.tensor([row["x"] for row in rows]))
    keys = affine(weights["Wk"], x, constants["M"]).tanh()
    mass = params.new_tensor([row["w"] for row in rows])
    ratios = {}
    for _, members, contributions in slot_contributions(weights, embedding, keys, mass, rows, slots, constants):
        ratios.update((i, weight.as_integer_ratio()) for i, weight in zip(members, contributions.tolist(), strict=True))
    assert len(ratios) == len(rows)
    denominator = max(value[1] for value in ratios.values())
    entries = []
    for i, (role, _) in enumerate(raw):
        numerator, divisor = ratios[i]
        assert denominator % divisor == 0 and numerator > 0
        entries.append((8 * owners_by_row[i] + role, numerator * (denominator // divisor)))
    return rows, slots, weights, constants, entries, raw, denominator


def edits(size, labels):
    outcome, rev = list(labels), [0] * size
    events = []
    for step in range(768):
        draw = hashlib.sha256(f"rtm/slot-correction/104/{size}/edit/{step}".encode()).digest()
        row = int.from_bytes(draw[:8], "big") % size
        outcome[row] ^= 1
        events.append(Edit(size, row, rev[row], rev[row] + 1, outcome[row]))
        rev[row] += 1
    return events


def timing_summary(durations, corrections):
    assert all(len(durations[k]) == 5 and min(durations[k]) > 0 for k in METHODS)
    ns = {method: median(durations[method]) for method in METHODS}
    return {"medianMicroseconds": {method: duration / (1000 * corrections) for method, duration in ns.items()},
            "scanReduction": 1 - ns["slotDelta"] / ns["slotScan"], "directRatio": ns["slotDelta"] / ns["directDelta"]}


def check_size(size, source, durations=None):
    rows, slots, weights, constants, weighted, raw, scale = prepared(size, source)
    labels = [r["y"] // 4 for r in rows]
    events = edits(size, labels)

    def open_reader(method):
        return Reader(size, raw if method == "directDelta" else weighted, labels, method,
                      1 if method == "directDelta" else len(slots))

    scan_reader, delta, direct = (open_reader(method) for method in METHODS)
    readers = (scan_reader, delta, direct)

    def check_torch():
        active = [{**row, "y": 4 * y} for row, y in zip(rows, delta.outcomes, strict=True)]
        reference = torch.tensor(slot_table(weights, {"rows": active, "slots": slots}, constants), dtype=torch.float64).flatten()
        cached = torch.tensor([x / scale for x in delta.state()], dtype=torch.float64)
        error = (cached - reference).abs().max().item()
        assert error <= 1e-10
        return error

    initial = [(tuple(reader.state()), reader.predict()) for reader in readers]
    errors = [check_torch()]
    for event in events:
        assert all(reader.correct(event) == "CORRECTED" for reader in readers)
        assert scan_reader.state() == delta.state() and scan_reader.predict() == delta.predict()
        assert direct.state() == scan(raw, scan_reader.outcomes, 8)
    errors.append(check_torch())
    frequent = max(range(size), key=delta.revisions.__getitem__)
    now = delta.revisions[frequent]
    for reader in readers:
        before = tuple(reader.state()), reader.predict(), tuple(reader.revisions), tuple(reader.outcomes)
        assert reader.correct(events[-1]) == "EXISTING"
        assert reader.correct(Edit(size, frequent, 0, 1, 0)) == "STALE"
        assert reader.correct(Edit(size + 1, frequent, now, now + 1, 0)) == "REJECTED"
        assert reader.correct(Edit(size, frequent, now, now + 2, 0)) == "REJECTED"
        assert reader.correct(Edit(size, size, 0, 1, 0)) == "REJECTED"
        assert before == (tuple(reader.state()), reader.predict(), tuple(reader.revisions), tuple(reader.outcomes))

    for event in reversed(events):
        current = delta.revisions[event.row]
        undo = Edit(size, event.row, current, current + 1, delta.outcomes[event.row] ^ 1)
        assert all(reader.correct(undo) == "CORRECTED" for reader in readers)
    assert initial == [(tuple(reader.state()), reader.predict()) for reader in readers]

    def timed(method):
        reader = open_reader(method)
        started = perf_counter_ns()
        for edit in events:
            reader.correct(edit)
            reader.predict()
        return perf_counter_ns() - started

    if durations is None:
        for method in METHODS:
            timed(method)
        rng = random.Random(10400 + size)
        durations = {method: [] for method in METHODS}
        for _ in range(5):
            order = list(METHODS)
            rng.shuffle(order)
            for method in order:
                durations[method].append(timed(method))
    return {"rows": size, "slots": len(slots), "corrections": len(events), "maxReferenceMassError": max(errors),
            "slotRowsPerScan": size, "deltaBinsPerCorrection": 2, "samplesNs": durations,
            **timing_summary(durations, len(events))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    started = monotonic()
    fixture = slot_fixture()
    archived = json.loads(args.verify.read_text()) if args.verify else None
    samples = {row["rows"]: row["samplesNs"] for row in archived["workloads"]} if archived else {}
    workloads = [check_size(size, fixture, samples.get(size)) for size in SIZES]
    keep = all(row["scanReduction"] >= 0.50 and row["directRatio"] <= 1.20 for row in workloads if row["rows"] >= 64)
    report = {"run": "104", "keepCost": keep, "workloads": workloads}
    if archived and "timingReplication" in archived:
        repeats = archived["timingReplication"]
        assert [row["rows"] for row in repeats] == list(SIZES)
        report["timingReplication"] = [{"rows": row["rows"], "samplesNs": row["samplesNs"],
                                        **timing_summary(row["samplesNs"], work["corrections"])}
                                       for row, work in zip(repeats, workloads, strict=True)]
    assert monotonic() - started <= 120
    verify_or_print(report, args.verify)


if __name__ == "__main__":
    main()
