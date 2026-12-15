"""Exercise the workload planner, receipts and model restore over two tool transports."""

import argparse
import json
import sys
from collections import Counter
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

import torch
from rtm_active_policy_transfer import CELLS, WORKLOADS, permitted
from rtm_directional_transport_holdout import Payload, http_tool, mcp_tool, stdio
from rtm_discovered_learned_memory import PROFILES, measures, policy_source
from rtm_function_worlds import descriptor, native_result
from rtm_policy_workload import workload_plan
from rtm_sparse_policy_transfer import (
    DEVELOPMENT,
    HELD_PER_GROUP,
    TARGETS,
    RuleControls,
    world,
)

from rtm_model.memory import Observation
from rtm_model.probes import ProbeStudy
from rtm_model.qwen import PersistentRTM

ROUTE = "/v2/validate-policy-sample"
API = {"openapi": "3.1.0", "info": {"title": "Bounded parser policy preview", "version": "2"}, "paths": {ROUTE: {
    "post": {"requestBody": {"content": {"application/json": {"schema": Payload.model_json_schema()}}}}
}}}
TRANSPORTS = ("openapi", "mcp")
ARMS = ("split", "workload")


def environment(number):
    return world("transport-policy-472", number, shifted=number >= HELD_PER_GROUP)


def transport_label(world, kind, profile, malformed, marker):
    policies, _ = environment(world)
    with closing(policy_source()) as db:
        a, b = measures(db, profile)
    return int(native_result(descriptor(kind, a, b, malformed), bool(policies[kind][a + 2 * b]), marker, target=True))


def execute(tools, counts, number, kind, cell, malformed, marker):
    transport = TRANSPORTS[(number + kind) % 2]
    counts[transport] += 1
    return tools[transport]({"world": number, "kind": kind, "profile": PROFILES[cell], "malformed": malformed, "marker": marker})


def bootstrap(model, tools, counts, number, support):
    records, seen = [], {}
    for kind, cell, malformed in sorted(support):
        if kind in TARGETS and cell:
            continue
        key = f"seed-{number}-{kind}-{cell}-{malformed}"
        observed = execute(tools, counts, number, kind, cell, malformed, key)
        seen[kind, cell, malformed] = observed
        records.append(Observation(key, key, descriptor(kind, cell & 1, cell >> 1, malformed), observed,
                                   "intervention" if cell else "observation"))
    model.memory.restore(records, len(records))
    sources = [tuple(seen[kind, cell, 1] for cell in range(4)) for kind in (0, 1)]
    anchors = {kind: seen[kind, 0, 1] for kind in TARGETS}
    return model.snapshot(), sources, anchors


def plans(model, kind, anchor, sources, rules, approved, demand):
    shapes, _, mass = rules.policy_weights(kind, sources, {0: anchor})
    allowed = permitted(approved)
    approved_descriptors = tuple(descriptor(kind, cell & 1, cell >> 1, 1) for cell in allowed)
    permitted_study = ProbeStudy(approved_descriptors, tuple((str(index), tuple(mask[i] for i in allowed))
                                                             for index, mask in enumerate(shapes)))
    probabilities = [sum(p * mask[i] for p, mask in zip(mass, shapes, strict=True)) / sum(mass) for i in allowed]
    split = permitted_study.plan(model.memory.revision, permitted_study.survivors(model.memory.observations), probabilities,
                                 epoch=model._probe_epoch)
    full = ProbeStudy(tuple(descriptor(kind, cell & 1, cell >> 1, 1) for cell in CELLS),
                      tuple((str(index), tuple(mask[1:])) for index, mask in enumerate(shapes)))
    workload = workload_plan(full, model.memory.revision, full.survivors(model.memory.observations), mass, demand,
                             approved_descriptors, epoch=model._probe_epoch)
    assert split.descriptor in approved_descriptors and workload.descriptor in approved_descriptors
    return {"split": split, "workload": workload}


def reject_receipt(model, plan, receipt):
    try:
        model.record_probe(plan, receipt)
    except ValueError:
        return
    raise AssertionError("A stale or mismatched receipt was admitted.")


def scope_trial(model, tools, counts, rules, number, kind, snapshot, sources, anchor):
    rng = Random(f"rtm/472/requests/{number}/{kind}")
    excluded = rng.choice((None, None, None, 1, 2))
    approved = tuple(cell for cell in CELLS if cell != excluded)
    demand = rng.choice(WORKLOADS)
    model.restore(snapshot)
    schedule = plans(model, kind, anchor, sources, rules, approved, demand)
    forecasts = {}
    for arm, stale in schedule.items():
        model.restore(snapshot)
        renewed = plans(model, kind, anchor, sources, rules, approved, demand)[arm]
        assert renewed.descriptor == stale.descriptor
        a, b = renewed.descriptor[4:6]
        cell = a + 2 * b
        assert cell in permitted(approved)
        key = f"active-{number}-{kind}-{arm}"
        result = execute(tools, counts, number, kind, cell, 1, key)
        receipt = Observation(key, key, renewed.descriptor, result, "intervention")
        reject_receipt(model, stale, receipt)
        reject_receipt(model, renewed, replace(receipt, descriptor=descriptor(kind, 1, 1, 1)))
        model.record_probe(renewed, receipt)
        reject_receipt(model, renewed, receipt)
        stored = model.snapshot()
        inputs = [descriptor(kind, value & 1, value >> 1, 1) for value in CELLS]
        initial_relations = model.memory._state_relations.clone()
        raw = model.memory.predict(inputs)
        expected = [rules.forecast(kind, sources, {0: anchor, cell: result}, point)[2] for point in CELLS]
        replay_qwen = number in (0, 1, HELD_PER_GROUP, HELD_PER_GROUP + 1)
        saved = model.predict(inputs) if replay_qwen else None
        imagined = replace(receipt, rejected=1 - result)
        model.correct(imagined)
        assert model.snapshot() != stored and not torch.equal(model.memory._state_relations, initial_relations)
        checked = execute(tools, counts, number, kind, cell, 1, f"{key}-recheck")
        assert checked == result
        model.correct(replace(receipt, rejected=checked))
        corrected = model.snapshot()
        assert corrected["observations"] == stored["observations"] and corrected["revision"] == stored["revision"] + 2
        model.restore(corrected)
        assert model.snapshot() == corrected and model.memory.predict(inputs) == raw
        assert torch.equal(model.memory._state_relations, initial_relations)
        if replay_qwen:
            assert model.predict(inputs) == saved
        restored = [rules.forecast(kind, sources, {0: anchor, cell: checked}, point)[2] for point in CELLS]
        forecasts[arm] = {"cell": cell, "observed": result, "probabilities": restored, "qwenReplay": replay_qwen}
        assert restored == expected and restored[cell - 1] == result
    return {"world": number, "target": kind, "group": "stable" if number < HELD_PER_GROUP else "shifted",
            "transport": TRANSPORTS[(number + kind) % 2], "approved": approved, "weights": demand, "forecasts": forecasts}


def summarize(rows):
    groups = {"all": rows}
    for field in ("group", "target", "transport"):
        for value in sorted({row[field] for row in rows}):
            groups[f"{field}/{value}"] = [row for row in rows if row[field] == value]
    scores = {}
    for name, examples in groups.items():
        scores[name] = {}
        for arm in ARMS:
            errors = [tuple((p - label) ** 2 for p, label in
                            zip(row["forecasts"][arm]["probabilities"], row["labels"], strict=True)) for row in examples]
            scores[name][arm] = {"weighted": mean(sum(w * e for w, e in zip(row["weights"], mistakes, strict=True))
                                                  for row, mistakes in zip(examples, errors, strict=True)),
                                 "uniform": mean(map(mean, errors)), "unprobedJoint": mean(m[-1] for m in errors)}
    diffs = {key: values["split"]["weighted"] - values["workload"]["weighted"] for key, values in scores.items()}
    return scores, diffs


def run(args):
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="active-policy-transport", warmup=False)
    rule = RuleControls([world("development", index) for index in range(DEVELOPMENT)])
    counts = Counter()
    with http_tool(transport_label, published=API, endpoint=ROUTE) as http, mcp_tool(__file__) as mcp:
        tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
        rows = []
        for number in range(2 * HELD_PER_GROUP):
            _, support = environment(number)
            snapshot, sources, anchors = bootstrap(model, tools, counts, number, support)
            rows.extend(scope_trial(model, tools, counts, rule, number, kind, snapshot, sources, anchors[kind]) for kind in TARGETS)
        commitment = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        for row in rows:
            number, kind = row["world"], row["target"]
            row["labels"] = [execute(tools, counts, number, kind, cell, 1, f"held-{number}-{kind}-{cell}") for cell in CELLS]
    scores, gains = summarize(rows)
    gates = {"pooledGain": gains["all"] >= .01,
             "groupRegressionBound": min(value for name, value in gains.items() if name != "all") >= -.015}
    return {"run": 472, "releaseCommit": args.release_commit, "forecastCommitment": commitment, "rows": rows,
            "heldRequests": sum(len(row["labels"]) for row in rows), "transportCalls": counts, "scores": scores,
            "gains": gains, "gates": gates, "accepted": all(gates.values()),
            "differentActions": sum(row["forecasts"]["split"]["cell"] != row["forecasts"]["workload"]["cell"] for row in rows),
            "qwenReplays": sum(row["forecasts"][arm]["qwenReplay"] for row in rows for arm in ARMS),
            "correctedAndReplayed": True}


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio"]:
        stdio(transport_label, name="Scoped policy parser")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--release-commit", required=True)
        print(json.dumps(run(parser.parse_args()), indent=2, sort_keys=True))
