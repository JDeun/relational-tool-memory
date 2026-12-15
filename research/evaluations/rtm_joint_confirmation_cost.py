"""Exact intervention costs for identifying and confirming two-role policy tables."""

import argparse
import json
from fractions import Fraction
from functools import cache
from itertools import combinations, product

from rtm_model.hypothesis_slots import FAMILIES, ThreeRoleBelief
from rtm_model.joint_probes import PROFILES, SUPPORTED, JointEvidence, contrasts, joint_policy

RUN = 624
PRIOR_FAMILY = {"one-context": Fraction(1, 4), "conjunction": Fraction(1, 2), "exclusive": Fraction(1, 4)}
PRIOR = {mask: PRIOR_FAMILY[family] / len(masks) for family, masks in FAMILIES.items() for mask in masks}
INITIAL = {"http": 0b0101, "mcp": 0b1001}


def planner(prior, mode):
    if mode == "joint":
        return joint_policy(prior)

    @cache
    def possible(known, values):
        return {mask: weight for mask, weight in prior.items() if mask & known == values}

    @cache
    def select(known, values, witnessed):
        remaining = possible(known, values)
        assert remaining
        if mode == "identify":
            if len(remaining) == 1:
                return Fraction(0), None
        elif not set(remaining) & SUPPORTED or (len(remaining) == 1 and all(contrasts(known, values, witnessed))):
            return Fraction(0), None
        targets = tuple(point for point in PROFILES if not witnessed & (1 << point))
        assert targets
        if mode == "fixed":
            targets = targets[:1]
        actions = []
        total = sum(remaining.values())
        for point in targets:
            bit = 1 << point
            chance = sum(weight for mask, weight in remaining.items() if mask & bit) / total
            expected = Fraction(1)
            for outcome, mass in ((0, 1 - chance), (bit, chance)):
                if mass:
                    future, _ = select(known | bit, values | outcome, witnessed | bit)
                    expected += mass * future
            actions.append((expected, point))
        return min(actions)

    return select


def simulate(select, known, mask):
    values, witnessed = known & mask, 0
    path = []
    while (decision := select(known, values, witnessed)[1]) is not None:
        bit = 1 << decision
        assert not witnessed & bit
        known |= bit
        values |= bit & mask
        witnessed |= bit
        path.append(decision)
    return path, (known, values, witnessed)


def encode(value):
    return {"numerator": value.numerator, "denominator": value.denominator, "decimal": float(value)}


def audit(initial):
    plans = {name: planner(PRIOR, name) for name in ("joint", "fixed", "identify")}
    totals = {name: Fraction(0) for name in (*plans, "assumeKnownTable")}
    worst_case = dict.fromkeys(totals, 0)
    per_mask = {}
    for mask, weight in sorted(PRIOR.items()):
        known_at_start = initial & mask
        choices = {name: simulate(plan, initial, mask) for name, plan in plans.items()}
        oracle = planner({mask: Fraction(1)}, "joint")
        choices["assumeKnownTable"] = simulate(oracle, initial, mask)
        assert all(len(choices["assumeKnownTable"][0]) <= len(choices[name][0]) for name in ("joint", "fixed"))
        for name, (actions, (known, values, witnessed)) in choices.items():
            totals[name] += weight * len(actions)
            worst_case[name] = max(worst_case[name], len(actions))
            if mask in SUPPORTED and name != "identify":
                assert all(contrasts(known, values, witnessed))
            if name in ("joint", "identify") and (name == "identify" or mask in SUPPORTED):
                assert [candidate for candidate in PRIOR if candidate & known == values] == [mask]
        per_mask[mask] = {"initialOutcomes": known_at_start, "bothRolesPresent": mask in SUPPORTED,
                          "actions": {name: actions for name, (actions, _) in choices.items()}}
    for name, plan in plans.items():
        model = sum(weight * plan(initial, initial & mask, 0)[0] for mask, weight in PRIOR.items())
        assert totals[name] == model
    assert totals["joint"] <= totals["fixed"] and totals["assumeKnownTable"] <= totals["joint"]
    return {"initialKnownMask": initial, "expectedActions": {name: encode(value) for name, value in totals.items()},
            "worstCaseActions": worst_case, "policies": per_mask}


def result():
    assert sum(PRIOR.values()) == 1
    return {"run": RUN, "prior": {mask: encode(value) for mask, value in PRIOR.items()},
            "bothRolesMasks": sorted(SUPPORTED), "initialEvidence": {name: audit(initial) for name, initial in INITIAL.items()}}


def three_candidate_result():
    profiles = tuple(range(8))
    full = (1 << len(profiles)) - 1
    masses = {0: Fraction(1, 16), full: Fraction(1, 16)}
    for left, right in combinations((4, 2, 1), 2):
        for mask, weight in PRIOR.items():
            cells = (2 * bool(profile & left) + bool(profile & right) for profile in profiles)
            table = sum(((mask >> cell) & 1) << index for index, cell in enumerate(cells))
            masses[table] = masses.get(table, 0) + weight / 3

    supported = {table for table in masses if sum(contrasts(full, table, full, width=3)) == 2}
    assert len(masses) == 38 and len(supported) == 30
    adaptive = joint_policy(masses, width=3)

    def fixed(known, values, witnessed):
        remaining = {table for table in masses if table & known == values}
        if (not remaining & supported or
                (len(remaining) == 1 and sum(contrasts(known, values, witnessed, width=3)) == 2)):
            return None, None
        return None, next(point for point in profiles if not witnessed & (1 << point))

    totals = {"adaptive": Fraction(0), "fixed": Fraction(0)}
    worst = dict.fromkeys(totals, 0)
    seeds = tuple((1 << left) | (1 << right) for left, right in combinations(profiles, 2))
    for seed in seeds:
        for table, weight in masses.items():
            for name, select in (("adaptive", adaptive), ("fixed", fixed)):
                actions, (known, values, witnessed) = simulate(select, seed, table)
                remaining = {candidate for candidate in masses if candidate & known == values}
                if table in supported:
                    assert remaining == {table}
                    assert contrasts(known, values, witnessed, width=3) == contrasts(full, table, full, width=3)
                else:
                    assert not remaining & supported
                totals[name] += weight * len(actions)
                worst[name] = max(worst[name], len(actions))
    assert totals["adaptive"] < totals["fixed"]
    total_mass = sum(masses.values()) * len(seeds)
    return {"run": 628, "distinctTruthTables": len(masses), "twoRoleTruthTables": len(supported),
            "initialProfilePairs": len(seeds), "terminalChecks": len(seeds) * len(masses),
            "expectedInterventions": {name: encode(value / total_mass) for name, value in totals.items()},
            "worstInterventions": worst}


def complete_grid_result():
    names = ("first", "second", "third")
    profiles = tuple(range(8))
    full = (1 << len(profiles)) - 1
    cohort = dict(zip(profiles, profiles, strict=True))
    history = {profile: (point, True) for profile, point in cohort.items()}
    counts = dict.fromkeys(range(4), 0)
    aliases = 0
    for table in range(full + 1):
        expected = tuple(name for name, bit in zip(names, (4, 2, 1), strict=True)
                         if any(((table >> profile) ^ (table >> (profile ^ bit))) & 1 for profile in profiles))
        complete = JointEvidence(names, profiles, {"approved": cohort}, full, table, {"approved": history})
        assert complete.complete_roles() == expected
        counts[len(expected)] += 1
        if len(expected) != 2:
            continue
        for missing in profiles:
            missing_bit = 1 << missing
            seen = full ^ missing_bit
            observed = table & seen
            seen_history = {profile: entry for profile, entry in history.items() if profile != missing}
            partial = JointEvidence(names, profiles, {"approved": cohort}, seen, observed, {"approved": seen_history})
            assert not partial.complete_roles()
            rival = table ^ missing_bit
            alternative = JointEvidence(names, profiles, {"approved": cohort}, full, rival, {"approved": history})
            assert rival & seen == observed and alternative.complete_roles() == names
            aliases += 1
    assert counts == {0: 2, 1: 6, 2: 30, 3: 218} and aliases == 240
    return {"run": 629, "binaryTruthTables": sum(counts.values()), "tablesByActiveRoleCount": counts,
            "indistinguishableWithOneMissingProfile": aliases}


def conditional_readout_result():
    checked = 0
    changes_if_third_varies = 0
    for table in range(256):
        belief = ThreeRoleBelief(table, frozenset({0}))
        differs = False
        for first, second, third, active in product((0, 1), repeat=4):
            masses, outcome = belief.read_joint(first, second, third, active)
            selected = 4 * first + 2 * second + third
            order = (selected, *(profile for profile in range(third, 8, 2) if profile != selected))
            expected = [(table >> profile) & 1 for profile in order]
            expected[0] &= active
            emitted = masses.index(1.)
            assert sum(masses) == 1. and outcome == expected[0]
            assert [(emitted >> index) & 1 for index in range(4)] == expected
            if active and ((table >> (selected ^ 1)) & 1) != outcome:
                differs = True
            checked += 1
        changes_if_third_varies += differs
    assert checked == 4096 and changes_if_third_varies == 240
    return {"run": 630, "binaryTruthTables": 256, "conditionalArraysChecked": checked,
            "truthTablesAffectedByThirdRole": changes_if_third_varies}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--three-candidates", action="store_true")
    variants.add_argument("--complete-grid", action="store_true")
    variants.add_argument("--conditional-readout", action="store_true")
    args = parser.parse_args()
    reports = ((args.conditional_readout, conditional_readout_result), (args.complete_grid, complete_grid_result),
               (args.three_candidates, three_candidate_result))
    run = next((report for enabled, report in reports if enabled), result)
    print(json.dumps(run(), sort_keys=True, indent=2))
