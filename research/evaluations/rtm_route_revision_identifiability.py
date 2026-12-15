"""Exact risk and identifiability limits under the staged revision fixtures."""

import argparse
import json
from fractions import Fraction
from functools import cache
from itertools import combinations
from pathlib import Path

import rtm_effective_route_memory as routes
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
import rtm_route_structure_revision as revision

from rtm_service.versioned_execution import ToolProtocolError

RUN = 606
HALF = Fraction(1, 2)
MASKS = tuple(range(16))


@cache
def mass(gate, branch, novel, mode):
    own = local.catalog()[gate][int(novel)]
    counts = [0] * 16
    for mask in own:
        if mode == "independent":
            counts[mask] = 1
        else:
            mapped = {"retained": mask, "inverted": mask ^ 15,
                      "rebound": revision.transform(mask, (1, 0, 2, 3), 0)}[mode]
            counts[mapped] = local.weight(gate, mask, branch)
    total = sum(counts)
    return tuple(Fraction(count, total) for count in counts)


def conditional(weights, known, seen, query):
    active = [(mask, weight) for mask, weight in enumerate(weights) if mask & known == seen]
    total = sum(weight for _, weight in active)
    if not total:
        return None
    return sum(weight for mask, weight in active if mask & (1 << query)) / total


def attribution(rows, *, previous_run):
    result = {}
    for panel in dict.fromkeys(row["panel"] for row in rows):
        items = [row for row in rows if row["panel"] == panel]
        bayes = retained = supported = unsupported = Fraction()
        missing = 0
        for row in items:
            gate, known, seen = local.observed_state(row, row["preview"])
            branch = row["effective"]["values"]["dispatch"]
            mode = panel if previous_run == revision.RUN else ("inverted" if panel == local.PANELS[-1] else "retained")
            novel = previous_run == revision.RUN or panel != local.PANELS[0]
            actual = conditional(mass(gate, branch, novel, mode), known, seen, row["query"])
            assert actual is not None
            earlier = conditional(mass(gate, branch, False, mode), known, seen, row["query"])
            observed = earlier if earlier is not None else HALF
            excess = (actual - observed) ** 2
            if earlier is None:
                missing += 1
                unsupported += excess
            else:
                supported += excess
            bayes += actual * (1 - actual)
            retained += actual * (1 - observed) ** 2 + (1 - actual) * observed ** 2
        assert retained == bayes + supported + unsupported
        result[panel] = {"cases": len(items), "unsupportedHistories": missing,
                         "targetRisk": str(bayes / len(items)), "sourceSupportRisk": str(retained / len(items)),
                         "overlapRegret": str(supported / len(items)), "missingRegret": str(unsupported / len(items))}
    return result


def hypotheses(gate, branch):
    parent = mass(gate, branch, False, "retained")
    variants = []
    for order, invert in revision.TRANSFORMS:
        remap = tuple(revision.transform(mask, order, invert) for mask in MASKS)
        inverse = tuple(order.index(point) for point in range(4))
        assert all(revision.transform(mapped, inverse, invert) == original for original, mapped in enumerate(remap))
        variants.append(tuple(parent[remap.index(mask)] for mask in MASKS))
    variants.append((Fraction(1, 16),) * 16)
    assert all(sum(weights) == 1 for weights in variants)
    return tuple(variants)


def signature(weights, budget):
    sections = []
    for points in combinations(range(4), budget):
        known = sum(1 << point for point in points)
        possible = tuple(seen for seen in MASKS if known & seen == seen)
        part = tuple(sum(weight for mask, weight in enumerate(weights) if mask & known == seen) for seen in possible)
        assert sum(part) == 1
        sections.extend(part)
    return tuple(sections)


def distinguish(gates, branch):
    variants = tuple(zip(*(hypotheses(gate, branch) for gate in gates), strict=True))
    ranks = [len({tuple(signature(weights, k) for weights in sections) for sections in variants}) for k in range(5)]
    assert ranks[0] == 1 and ranks == sorted(ranks)
    return ranks


def binding_guards(rows):
    entry = rows[0]["effective"]
    role = rows[0]["transport"]
    name = f"{role}-{entry['request']['scope_id']}"
    args = role, entry["request"], entry["packet"]
    assert routes.observe(*args, namespace=revision.NAMESPACE, policy_version=revision.VERSION, evidence_scope=name) == entry
    count = 0
    for old_version, foreign_scope in ((revision.VERSION, f"{role}-different"), ("retired-version", name)):
        try:
            routes.observe(*args, namespace=revision.NAMESPACE, policy_version=old_version, evidence_scope=foreign_scope)
        except ToolProtocolError:
            count += 1
        else:
            raise AssertionError("A scope or version mismatch was accepted.")
    return count


def audit(old_revision, structure_revision):
    first, second = (stage.load_archive(path) for path in (old_revision, structure_revision))
    assert (first["run"], second["run"]) == (local.RUN, revision.RUN) and first["mode"] == second["mode"] == "held"
    return {"run": RUN, "attribution604": attribution(first["rows"], previous_run=local.RUN),
            "attribution605": attribution(second["rows"], previous_run=revision.RUN),
            "hypothesisCounts": {f"route{branch}": {"oneApprovalState": distinguish((15,), branch),
                                                     "allApprovalStates": distinguish(tuple(local.catalog()), branch)}
                                 for branch in (0, 1)}, "rejectedScopeOrVersion": binding_guards(second["rows"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-held", required=True, type=Path)
    parser.add_argument("--structure-held", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.local_held, args.structure_held), indent=2, sort_keys=True))
