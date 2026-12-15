"""Compare matched axis averaging for the learned relation and individual memories."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

import torch

import rtm_complement_memory as complement
import rtm_grouped_memory_training as grouped
import rtm_signed_route_transfer as signed

RUN = 547
HELD = "rtm/547/independent-axis-native"
TRANSFORMS = tuple(product((0, 1), repeat=3))


def convert(descriptor, transform):
    flip_first, flip_second, swap = transform
    first, second = descriptor[-3:-1]
    if swap:
        first, second = second, first
    return (*descriptor[:-3], first ^ flip_first, second ^ flip_second, descriptor[-1])


class AxisAverage:
    def __init__(self, memory):
        self.memory = memory

    def restore(self, observations, revision):
        self.observations = tuple(observations)
        self.revision = revision

    def predict(self, descriptors):
        readings = []
        for transform in TRANSFORMS:
            rows = [replace(row, descriptor=convert(row.descriptor, transform)) for row in self.observations]
            self.memory.restore(rows, self.revision)
            probability = self.memory.predict([convert(point, transform) for point in descriptors])
            readings.append(probability)
        return [mean(values) if all(x is not None for x in values) else None
                for values in zip(*readings, strict=True)]


def native_provider(*, episode, profile, malformed, sequence):
    assert 0 <= episode < complement.CASES and 0 <= profile < 4 and 0 <= sequence < 10000
    kind, mask, *_ = grouped.world_policy(HELD, episode, shifted=episode >= 128)
    rejected = signed.native(kind, bool(malformed and mask & (1 << profile)), episode * 10000 + sequence)
    identity = sha256(f"{HELD}/{episode}/{profile}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": identity}


def summary(rows):
    panels = {
        panel: {arm: grouped.score([row["predictions"][arm][index] for row in rows],
                                   [row["labels"][index] for row in rows])
                for arm in rows[0]["predictions"]}
        for index, panel in enumerate(("unseen", "seenContext", "normal"))
    }
    comparisons = {}
    for candidate, baseline in (("relationAxisAverage", "equivariant"),
                                ("individualAxisAverage", "equivariantIndividual"),
                                ("relationAxisAverage", "individualAxisAverage"),
                                ("relationAxisAverage", "empirical")):
        benefits = []
        for row in rows:
            label = row["labels"][0]
            p, q = (row["predictions"][method][0] for method in (baseline, candidate))
            benefits.append(((.5 if p is None else p) - label) ** 2 - ((.5 if q is None else q) - label) ** 2)
        comparisons[f"{candidate}Over{baseline}"] = {"gain": mean(benefits), "interval": grouped.confidence_interval(benefits)}
    return {"panels": panels, "unseenPairs": comparisons}


def verify_corrections(rows, candidate):
    changed = 0
    for row in rows:
        world = row["world"]
        kind, _, hidden, *_ = grouped.world_policy(HELD, world, shifted=row["shifted"])
        support = [
            grouped.row_for(kind, i, point, defect, group, provenance, stored["execution"]["rejected"])
            for i, ((point, defect, group, provenance), stored) in enumerate(
                zip(grouped.layout(HELD, world, hidden), row["support"], strict=True))
        ]
        original = next(item for item in support if item.kind == "intervention")
        queries = [grouped.context(kind, *point) for point in row["points"]]
        original_forecast = row["predictions"]["relationAxisAverage"]
        candidate.restore([replace(item, rejected=1 - original.rejected) if item == original else item
                           for item in support], 2)
        changed += int(candidate.predict(queries) != original_forecast)
        actual = row["correction"]["execution"]["rejected"]
        assert actual == original.rejected
        candidate.restore([replace(item, rejected=actual) if item == original else item for item in support], 3)
        assert candidate.predict(queries) == original_forecast
    return {"changed": changed, "restored": len(rows)}


def evaluate(folder, release, calls):
    training = json.loads((folder / "training.json").read_text())
    original = complement.load_models(folder, training)
    paired = AxisAverage(original["equivariant"])
    individual = AxisAverage(original["equivariantIndividual"])
    models = {"equivariant": original["equivariant"], "equivariantIndividual": original["equivariantIndividual"],
              "relationAxisAverage": paired, "individualAxisAverage": individual}
    rows, seal = grouped.collect(models, torch.tensor(training["histogram"]), calls, HELD, complement.CASES,
                                correction_arm="equivariant", tool_names=signed.TOOLS)
    return {"run": RUN, "release": release, "training": training, "predictionSeal": seal,
            "summary": summary(rows), "axisGroupsPerAverage": len(TRANSFORMS),
            "correction": verify_corrections(rows, paired), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(native_provider, name="Native validation axis holdout", structured=True, payload_model=grouped.Probe)
        return
    if args.audit:
        archived = json.loads(args.audit.read_text())
        calls = dict.fromkeys(("openapi", "mcp"), lambda payload: native_provider(**payload))
        replay = evaluate(args.weights, archived["release"], calls)
        assert json.loads(json.dumps(replay)) == archived
        result = {"run": RUN, "verifiedPolicies": len(replay["rows"]), "predictionSeal": replay["predictionSeal"]}
    else:
        with (grouped.http_tool(native_provider, published=grouped.API, endpoint=grouped.ROUTE, structured=True) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            result = evaluate(args.weights, args.release, {"openapi": http, "mcp": mcp})
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
