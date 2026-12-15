"""Compare bounded witness selection with reading every event in a snapshot."""

import argparse
from itertools import product
import json
from random import Random

from torch import nn

from rtm_model.memory import Observation
from rtm_model.schema_memory import SchemaRTM
from rtm_model.schema_relation import AUTOMATIC_INSTRUMENT, RelationProjection, select_relation_instruments, supported_relation


PRIOR = {"one-context": .25, "conjunction": .50, "exclusive": .25}
CONDITIONS = ("fixed", "one-auto", "two-auto", "coupled", "shared-source", "late-contradiction")


class Reader(nn.Module):
    scope = "equivalence-fixture"
    weights_digest = "decoded-separately"


def evaluate(count, mode):
    rng = Random(f"rtm/459/evidence/{mode}/{count}")
    first, second = ("instrument", "first"), ("instrument", "second")
    axes = (first, ("request-b",)) if mode == "fixed" else (
        AUTOMATIC_INSTRUMENT, ("request-b",)) if mode == "one-auto" else (AUTOMATIC_INSTRUMENT, AUTOMATIC_INSTRUMENT)
    projection = RelationProjection(("capability",), ("bad",), axes)
    active = tuple(product((0, 1), repeat=4))
    points = [{("capability",): 0, ("bad",): bad, ("request-b",): request_b, ("auxiliary",): auxiliary}
              for a, b, bad, request_b in active for auxiliary in (0, 1)]
    values = {"first": [a for a, b, bad, request_b in active for _ in (0, 1)],
              "second": [a if mode == "coupled" else b for a, b, bad, request_b in active for _ in (0, 1)]}
    memory = SchemaRTM(Reader(), "grid", points,
                       instrumentation={"purpose": "Verify equivalent evidence", "channels": {"first": "A", "second": "B"}},
                       relation_projection=projection, hypothesis_prior=PRIOR,
                       request_identities=[f"{index:064x}" for index in range(len(points))])
    sources, evidence = {}, []
    for index in range(count):
        point = index if index < len(points) else rng.randrange(len(points))
        a, b, bad, request_b = active[point // 2]
        governed = request_b if mode in ("fixed", "one-auto") else b
        rejected = int(bool(bad and (a ^ governed)))
        if mode == "late-contradiction" and index == count - 1:
            rejected ^= 1
        receipt = f"receipt-{index}"
        sources[receipt] = "shared" if mode == "shared-source" else f"source-{rng.randrange(5)}"
        evidence.append((receipt, {"point": point, "rejected": rejected,
                                   "kind": "intervention" if index % 3 == 0 else "observation"}))
    live = memory.fresh_projection(evidence, measurements=values)
    batches = []

    def lookup(identities):
        batches.append(len(identities))
        return {receipt: sources[receipt] for receipt in identities}

    measured = [{first: values["first"][i], second: values["second"][i]} for i in range(len(points))]
    full_projection = [(points[row["point"]], measured[row["point"]], row["rejected"], row["kind"], sources[receipt])
                       for receipt, row in evidence]
    if projection.automatic:
        selected = select_relation_instruments(full_projection, {first, second}, projection.automatic_count)
    else:
        selected = ()
    reduced = live._relation_rows(lookup)
    assert sum(batches) == count and max(batches) <= 256
    if selected is None:
        assert reduced is None
        return {"events": count, "mode": mode, "rolesIdentified": False, "matchedDescriptors": 0}

    reduced_rows, reduced_selected = reduced
    assert reduced_selected == selected
    full_rows = [Observation(receipt, source, projection.descriptor({**point, **reading}, selected), outcome, kind)
                 for (receipt, _), (point, reading, outcome, kind, source) in zip(evidence, full_projection, strict=True)]
    full_belief = live.hypothesis_slots.restore(full_rows)
    reduced_belief = live.hypothesis_slots.restore(reduced_rows)
    assert (full_belief is None) == (reduced_belief is None)
    if full_belief is not None:
        assert full_belief.observations == reduced_belief.observations
    for point, readings in zip(points, measured, strict=True):
        descriptor = projection.descriptor({**point, **readings}, selected)
        assert supported_relation(full_rows, descriptor) == supported_relation(reduced_rows, descriptor)
        if full_belief is not None:
            assert live.hypothesis_slots.read(full_belief, descriptor) == live.hypothesis_slots.read(reduced_belief, descriptor)

    def missing_last(identities):
        return {receipt: sources[receipt] for receipt in identities if receipt != evidence[-1][0]}

    assert live._relation_rows(missing_last) is None
    return {"events": count, "mode": mode, "rolesIdentified": True, "matchedDescriptors": len(points),
            "witnesses": len(reduced_rows), "contradiction": full_belief is None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    comparisons = [evaluate(count, mode) for count, mode in product((257, 1025, 2049), CONDITIONS)]
    print(json.dumps({"run": 459, "releaseCommit": args.release_commit, "cases": comparisons,
                      "equivalent": True, "approvedCustomerCases": 0}, indent=2, sort_keys=True))
