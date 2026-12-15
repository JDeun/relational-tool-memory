"""Exact intervention costs for identifying and confirming two-role policy tables."""

from fractions import Fraction
from functools import cache
import json

from rtm_model.hypothesis_slots import FAMILIES

RUN = 624
PROFILES = tuple(range(4))
PRIOR_FAMILY = {"one-context": Fraction(1, 4), "conjunction": Fraction(1, 2), "exclusive": Fraction(1, 4)}
PRIOR = {mask: PRIOR_FAMILY[family] / len(masks) for family, masks in FAMILIES.items() for mask in masks}
INITIAL = {"http": 0b0101, "mcp": 0b1001}


def contrasts(known, values, interventions):
    confirmed = []
    for axis in (1, 2):
        pairs = ((point, point ^ axis) for point in PROFILES if not point & axis)
        supported = False
        for a, b in pairs:
            pair = (1 << a) | (1 << b)
            if (known & pair == pair and (values & pair).bit_count() == 1 and interventions & pair):
                supported = True
                break
        confirmed.append(supported)
    return tuple(confirmed)


SUPPORTED = {mask for mask in PRIOR if all(contrasts(15, mask, 15))}


def planner(prior, mode):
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


if __name__ == "__main__":
    print(json.dumps(result(), sort_keys=True, indent=2))
