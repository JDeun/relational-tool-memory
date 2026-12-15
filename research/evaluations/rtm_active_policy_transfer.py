"""Choose one authorized parser probe with a joint distribution of policies."""

import argparse
import json
from contextlib import closing
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import torch
from rtm_discovered_learned_memory import PROFILES, measures, policy_source
from rtm_function_worlds import descriptor
from rtm_joint_policy_transfer import JointEvents, JointPairs
from rtm_sparse_policy_transfer import (
    DEVELOPMENT,
    HELD_PER_GROUP,
    TARGETS,
    RuleControls,
    actual,
    effects,
    restore_training,
    table,
    world,
)

from rtm_model.memory import Observation
from rtm_model.probes import ProbePlan, ProbeStudy, validate_receipt

CELLS = (1, 2, 3)
ARMS = ("split", "direct", "events", "pairs")
WORKLOADS = ((.45, .15, .40), (.15, .45, .40), (.15, .15, .70))
TARGET_NAMES = {2: "base32", 3: "utf16"}


def distribution(tables, mass):
    total = sum(mass)
    assert total > 0
    return [(bits, weight / total) for bits, weight in zip(tables, mass, strict=True) if weight > 0]


def intervention_gain(policies, action, demand):
    probability = sum(mass * bits[action] for bits, mass in policies)
    if probability <= 0 or probability >= 1:
        return 0
    variance = probability * (1 - probability)
    gain = 0
    for query, weight in zip(CELLS, demand, strict=True):
        marginal = sum(mass * bits[query] for bits, mass in policies)
        joint = sum(mass * bits[query] * bits[action] for bits, mass in policies)
        gain += weight * (joint - probability * marginal) ** 2 / variance
    return gain


def permitted(approved):
    return tuple(cell for cell in approved if cell in (1, 2))


def choose(policies, approved, demand):
    options = [(round(float(intervention_gain(policies, cell, demand)), 12), -cell) for cell in permitted(approved)]
    gain, negated = max(options, default=(0, 0))
    return -negated if gain > 0 else None


def verify_gains():
    tables = [table(0, bits) for bits in product((0, 1), repeat=3)]
    demand = (Fraction(1, 6), Fraction(1, 3), Fraction(1, 2))
    comparisons = 0
    for mask in range(1, 1 << len(tables)):
        selected = [row for i, row in enumerate(tables) if mask & (1 << i)]
        policies = distribution(selected, [Fraction(i + 1) for i in range(len(selected))])

        def loss(rows):
            probabilities = [sum(weight * bits[query] for bits, weight in rows) for query in CELLS]
            return sum(importance * p * (1 - p) for importance, p in zip(demand, probabilities, strict=True))

        for cell in CELLS:
            expected = 0
            for outcome in (0, 1):
                remaining = [(bits, mass) for bits, mass in policies if bits[cell] == outcome]
                if remaining:
                    total = sum(mass for _, mass in remaining)
                    expected += total * loss([(bits, mass / total) for bits, mass in remaining])
            assert intervention_gain(policies, cell, demand) == loss(policies) - expected
            comparisons += 1
    assert choose(policies, (3,), demand) is None
    return comparisons


def initial_evidence(db, policies, support, run_key):
    records, seen = [], {}
    for kind, cell, malformed in sorted(support):
        if kind in TARGETS and cell != 0:
            continue
        key = f"{run_key}-seed-{kind}-{cell}-{malformed}"
        result = actual(db, policies, kind, cell, malformed, key)
        seen[kind, cell, malformed] = result
        records.append(Observation(key, key, descriptor(kind, *measures(db, PROFILES[cell]), malformed), result,
                                   "intervention" if cell else "observation"))
    sources = tuple(tuple(seen[kind, cell, 1] for cell in range(4)) for kind in (0, 1))
    anchors = {kind: seen[kind, 0, 1] for kind in TARGETS}
    return records, sources, anchors


def plan_arms(kind, sources, anchor, models, rules, approved, demand):
    candidates, _, weights = rules.policy_weights(kind, sources, {0: anchor})
    policies = distribution(candidates, weights)
    allowed = permitted(approved)
    study = ProbeStudy(tuple(descriptor(kind, cell & 1, cell >> 1, 1) for cell in allowed),
                       tuple((str(i), tuple(bits[cell] for cell in allowed)) for i, bits in enumerate(candidates)))
    probabilities = tuple(sum(mass * bits[cell] for bits, mass in policies) for cell in allowed)
    ranked = study.plan(0, study.hypotheses, probabilities, epoch=object())
    a, b = ranked.descriptor[4:6]
    actions = {"split": a + 2 * b, "direct": choose(policies, approved, demand)}
    for name, model in models.items():
        _, posteriors = model.policy_posteriors()
        tables, masses = posteriors[kind]
        actions[name] = choose(distribution(tables.int().tolist(), masses.tolist()), approved, demand)
    assert all(cell in allowed for cell in actions.values())
    return actions, tuple(name for name, _ in study.hypotheses)


def assert_stale(plan, memory, receipt, epoch):
    try:
        validate_receipt(plan, memory.revision, receipt, epoch=epoch)
    except ValueError:
        return
    raise AssertionError("A stale or substituted intervention was accepted.")


def actually_probe(db, name, cell, records, kind, hypotheses, policies, models, key):
    memory = models["pairs"]
    memory.restore(records, 0)
    chosen = descriptor(kind, *measures(db, PROFILES[cell]), 1)
    epoch = object()
    probe = ProbePlan(memory.revision, chosen, hypotheses, epoch)
    marker = f"{key}-{name}-probe-{cell}"
    found = actual(db, policies, kind, cell, 1, marker)
    receipt = Observation(marker, marker, chosen, found, "intervention")
    assert_stale(probe, memory, replace(receipt, descriptor=descriptor(kind, 0, 0, 1)), epoch)
    validate_receipt(probe, memory.revision, receipt, epoch=epoch)
    memory.observe(receipt)
    assert_stale(probe, memory, receipt, epoch)
    queries = tuple(descriptor(kind, *measures(db, PROFILES[i]), 1) for i in CELLS)
    saved = memory.predict(queries)
    relations = memory._state_relations.clone()
    assert saved[cell - 1] == found
    memory.correct(replace(receipt, rejected=1 - found))
    assert memory.predict(queries)[cell - 1] == 1 - found
    checked = actual(db, policies, kind, cell, 1, f"{marker}-recheck")
    assert checked == found
    memory.correct(replace(receipt, rejected=checked))
    revision = memory.revision
    memory.restore(reversed(memory.observations), revision)
    assert memory.revision == revision and torch.equal(memory._state_relations, relations)
    assert memory.predict(queries) == saved
    return found


def scope_trial(db, models, rules, policies, support, index, group):
    run_key = f"{group}-{index}"
    records, sources, anchors = initial_evidence(db, policies, support, run_key)
    for model in models.values():
        model.restore(records, 0)
    prepared = []
    for kind in TARGETS:
        rng = Random(f"rtm/471/requests/{group}/{index}/{kind}")
        excluded = rng.choice((None, None, None, 1, 2))
        approved = tuple(cell for cell in CELLS if cell != excluded)
        demand = rng.choice(WORKLOADS)
        actions, hypotheses = plan_arms(kind, sources, anchors[kind], models, rules, approved, demand)
        prepared.append((kind, approved, demand, actions, hypotheses))
    rows = []
    for kind, approved, demand, actions, hypotheses in prepared:
        initial = anchors[kind]
        predictions = {}
        for name, cell in actions.items():
            observed = actually_probe(db, name, cell, records, kind, hypotheses, policies, models, f"{run_key}-{kind}")
            values = [rules.forecast(kind, sources, {0: initial, cell: observed}, query)[2] for query in CELLS]
            assert values[cell - 1] == observed
            predictions[name] = {"cell": cell, "observed": observed, "probabilities": values}
        transferred = [table(initial, effects(source)) for source in sources]
        disagreement = [cell for cell in CELLS if transferred[0][cell] != transferred[1][cell]]
        rows.append({"world": index, "group": group, "target": kind, "approved": approved, "demand": demand,
                     "sourceDisagreement": disagreement, "predictions": predictions})
    return rows


def run(args):
    torch.set_num_threads(4)
    models, manifest = restore_training(args.trained, args.training_commit, (JointPairs, JointEvents))
    rules = RuleControls([world("development", index) for index in range(DEVELOPMENT)])
    with closing(policy_source()) as db:
        rows, settings = [], []
        for group, index in product(("stable", "shifted"), range(HELD_PER_GROUP)):
            policies, support = world(f"active-471-{group}", index, shifted=group == "shifted")
            values = scope_trial(db, models, rules, policies, support, index, group)
            rows.extend(values)
            settings.extend([policies] * len(values))
        commitment = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        for row, policies in zip(rows, settings, strict=True):
            key = f"{row['group']}-{row['world']}-target-{row['target']}-held"
            row["labels"] = [actual(db, policies, row["target"], cell, 1, f"{key}-{cell}") for cell in CELLS]
    groups = {"all": rows, "invariant": [row for row in rows if not row["sourceDisagreement"]]}
    groups.update({key: [row for row in rows if row["group"] == key] for key in ("stable", "shifted")})
    groups.update({name: [row for row in rows if row["target"] == kind] for kind, name in TARGET_NAMES.items()})
    scores = {key: summarize(examples) for key, examples in groups.items() if examples}

    def meets_bar(candidate, comparisons):
        def gain(group, control):
            return scores[group][control]["weighted"] - scores[group][candidate]["weighted"]

        return (all(gain("all", control) >= .01 for control in comparisons)
                and all(gain(g, control) >= -.015 for control, g in
                        product(comparisons, ("stable", "shifted", *TARGET_NAMES.values()))))

    return {"run": 471, "releaseCommit": args.release_commit, "weightSha256": manifest["weightSha256"],
            "actionGainChecks": verify_gains(), "forecastCommitment": commitment, "rows": rows, "scores": scores,
            "heldRequests": sum(len(row["labels"]) for row in rows), "interventionsPerArm": len(rows),
            "separatingActions": {name: sum(r["predictions"][name]["cell"] in r["sourceDisagreement"] for r in rows) for name in ARMS},
            "differsFromSplit": {name: sum(r["predictions"][name]["cell"] != r["predictions"]["split"]["cell"] for r in rows)
                                 for name in ARMS},
            "pairsAccepted": meets_bar("pairs", ("direct", "split", "events")),
            "directAccepted": meets_bar("direct", ("split",)), "correctedAndReplayed": True}


def summarize(rows):
    results = {}
    for name in ARMS:
        errors = [tuple((p - label) ** 2 for p, label in
                        zip(row["predictions"][name]["probabilities"], row["labels"], strict=True)) for row in rows]
        results[name] = {"weighted": mean(sum(w * e for w, e in zip(row["demand"], row_error, strict=True))
                                          for row, row_error in zip(rows, errors, strict=True)),
                         "uniform": mean(map(mean, errors)), "unprobedJoint": mean(values[-1] for values in errors)}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--training-commit", required=True)
    parser.add_argument("--release-commit", required=True)
    print(json.dumps(run(parser.parse_args()), indent=2, sort_keys=True))
