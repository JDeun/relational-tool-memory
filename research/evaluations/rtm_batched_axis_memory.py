"""Replay the R547 relation reader with cached sequential and batched writes."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter_ns

import torch
from safetensors.torch import load_file

import rtm_axis_symmetric_memory as axis
import rtm_complement_memory as complement
import rtm_grouped_memory_training as grouped
from rtm_model.memory import State

RUN = 549


def stored_state(memory):
    return State(*(getattr(memory, f"_state_{name}") for name in State._fields))


class CachedAxis:
    def __init__(self, memory):
        self.memory = memory

    def restore(self, observations, revision):
        self.states = []
        for transform in axis.TRANSFORMS:
            self.memory.restore([replace(row, descriptor=axis.convert(row.descriptor, transform))
                                 for row in observations], revision)
            self.states.append((stored_state(self.memory), self.memory.reflected_state()))

    def predict(self, points):
        readings = []
        for transform, (state, opposite) in zip(axis.TRANSFORMS, self.states, strict=True):
            inputs = self.memory.key.weight.new_tensor([[axis.convert(point, transform) for point in points]])
            result = complement.combine(self.memory.read_state(state, inputs),
                                        self.memory.read_state(opposite, inputs), inputs)
            supported = self.memory.supported(state, inputs)[0].tolist()
            readings.append([p if ready else None for p, ready in zip(result.sigmoid()[0].tolist(), supported, strict=True)])
        return [mean(row) if all(p is not None for p in row) else None for row in zip(*readings, strict=True)]


def transformed(memory, points):
    return memory.key.weight.new_tensor([[axis.convert(point, transform) for point in points]
                                         for transform in axis.TRANSFORMS])


class BatchedAxis:
    def __init__(self, memory, *, pair_limit=None):
        self.memory = memory
        self.pair_limit = pair_limit

    def write_views(self, descriptors, outcomes, mass, groups):
        rows = descriptors.shape[1]
        pairs = max(1, rows * (rows - 1) // 2)
        views = len(descriptors)
        size = views if self.pair_limit is None else min(views, max(1, self.pair_limit // pairs))
        self.batch_sizes = tuple(min(size, views - start) for start in range(0, views, size))
        if size == views:
            return self.memory.write_state(descriptors, outcomes, mass, groups)
        pieces = [self.memory.write_state(descriptors[start:start + size], outcomes[start:start + size],
                                          mass[start:start + size], groups[start:start + size])
                  for start in range(0, views, size)]
        return State(*(torch.cat(field) for field in zip(*pieces, strict=True)))

    def restore(self, observations, revision):
        ordered = sorted(observations, key=lambda row: row.identity)
        group_sizes = Counter(row.group for row in ordered)
        sources = {name: index for index, name in enumerate(sorted(group_sizes))}
        x = transformed(self.memory, [row.descriptor for row in ordered])
        views = len(axis.TRANSFORMS)
        y = x.new_tensor([row.rejected for row in ordered]).expand(views, -1)
        opposite = torch.where(x[..., -1].bool(), 1 - y, y)
        groups = torch.tensor([sources[row.group] for row in ordered], device=x.device).expand(views * 2, -1)
        mass = x.new_tensor([1 / group_sizes[row.group] for row in ordered]).expand(views * 2, -1)
        self.state = self.write_views(torch.cat((x, x)), torch.cat((y, opposite)), mass, groups)

    def predict(self, points):
        inputs = transformed(self.memory, points)
        joined = torch.cat((inputs, inputs))
        regular, opposite = self.memory.read_state(self.state, joined).chunk(2)
        ready = self.memory.supported(self.state, joined).all(dim=0).tolist()
        predictions = complement.combine(regular, opposite, inputs).sigmoid().double().mean(0).tolist()
        return [p if supported else None for p, supported in zip(predictions, ready, strict=True)]


class BatchedWriteAxis(BatchedAxis, CachedAxis):
    def restore(self, observations, revision):
        super().restore(observations, revision)
        count = len(axis.TRANSFORMS)

        def view(index):
            return State(*(field[index:index + 1] for field in self.state))

        self.states = [(view(n), view(n + count)) for n in range(count)]

    def predict(self, points):
        return CachedAxis.predict(self, points)


def evidence(record):
    world = record["world"]
    kind, _, hidden, *_ = grouped.world_policy(axis.HELD, world, shifted=record["shifted"])
    support = tuple(grouped.row_for(kind, i, point, defect, group, provenance, stored["execution"]["rejected"])
                    for i, ((point, defect, group, provenance), stored) in enumerate(
                        zip(grouped.layout(axis.HELD, world, hidden), record["support"], strict=True)))
    queries = [grouped.context(kind, *point) for point in record["points"]]
    target = next(row for row in support if row.kind == "intervention")
    confirmed = record["correction"]["execution"]["rejected"]
    assert confirmed == target.rejected
    return support, queries, target, confirmed


def compare(artifact, readers):
    workloads, differences, classifications = [], [], 0
    for row in artifact["rows"]:
        support, queries, target, confirmed = evidence(row)
        recorded = row["predictions"]["relationAxisAverage"]
        for name, reader in readers.items():
            reader.restore(support, 1)
            scores = reader.predict(queries)
            if name == "cachedSerial":
                assert scores == recorded
            for p, q in zip(scores, recorded, strict=True):
                assert (p is None) == (q is None)
                if p is not None:
                    differences.append(abs(p - q))
                    classifications += int((p >= .5) != (q >= .5))
            wrong = [replace(record, rejected=1 - confirmed) if record == target else record for record in support]
            reader.restore(wrong, 2)
            assert reader.predict(queries) != scores
            restored = [replace(record, rejected=confirmed) if record == target else record for record in support]
            reader.restore(restored, 3)
            assert reader.predict(queries) == scores
        if row["world"] // 4 % 4 == 0:
            workloads.append((support, queries))
    assert max(differences) <= 2e-5 and classifications == 0 and len(workloads) == 64
    return workloads, {"maxProbabilityDelta": max(differences), "classDisagreements": classifications,
                       "heldPolicies": len(artifact["rows"]), "restoredPerArm": len(artifact["rows"])}


def latency(distribution):
    ordered = sorted(distribution)
    return {"meanMs": mean(ordered) / 1e6, "p95Ms": ordered[ceil(.95 * len(ordered)) - 1] / 1e6,
            "samples": len(ordered)}


def measure(workloads, readers, *, mixed=False):
    timing = {name: {"write": [], "read": [], **({"writeAndFourReads": []} if mixed else {})} for name in readers}
    order = tuple(readers)
    for run in range(3):
        for index, (support, queries) in enumerate(workloads):
            for name in order if (run + index) % 2 == 0 else reversed(order):
                reader = readers[name]
                start = transaction = perf_counter_ns()
                reader.restore(support, run + 1)
                timing[name]["write"].append(perf_counter_ns() - start)
                for _ in range(4):
                    start = perf_counter_ns()
                    reader.predict(queries)
                    timing[name]["read"].append(perf_counter_ns() - start)
                if mixed:
                    timing[name]["writeAndFourReads"].append(perf_counter_ns() - transaction)
    return {name: {phase: latency(series) for phase, series in phases.items()} for name, phases in timing.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--batched-write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    archive = json.loads(args.archive.read_text())
    assert archive["run"] == axis.RUN
    assert grouped.digest(args.weights) == archive["training"]["runs"]["equivariant"]["sha256"]
    model = complement.PolarRelation().eval().requires_grad_(False)
    model.load_state_dict(load_file(args.weights), strict=True)
    readers = {"cachedSerial": CachedAxis(model), "batched": BatchedAxis(model)}
    if args.batched_write:
        readers["batchedWrite"] = BatchedWriteAxis(model)
    with torch.inference_mode():
        workloads, equivalence = compare(archive, readers)
        if args.batched_write:
            Random(55001).shuffle(workloads)
        timings = measure(workloads, readers, mixed=args.batched_write)
    print(json.dumps({"run": 550 if args.batched_write else RUN, "release": args.release,
                      "archiveSeal": archive["predictionSeal"],
                      "equivalence": equivalence, "timings": timings}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
