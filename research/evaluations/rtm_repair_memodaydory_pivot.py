"""PIVOT. Exact extra state for a one-mode correction at latent input 11."""

import json
from collections import defaultdict
from itertools import product
from math import comb

DEN = 16
FIRST = (0, 1, 1)
SECONDS = ((0, 0, 1), (0, 1, 0))


def simplex():
    for a in range(DEN + 1):
        for b in range(DEN - a + 1):
            for c in range(DEN - a - b + 1):
                yield a, b, c, DEN - a - b - c


def project(law, tables):
    if len(tables) == 1:
        return sum(p * bit for p, bit in zip(law, tables[0], strict=True))
    masses = [0] * 4
    for p, a, b in zip(law, *tables, strict=True):
        masses[2 * a + b] += p
    return tuple(masses)


def flip(tables, mode):
    changed = list(tables)
    row = changed[mode]
    changed[mode] = (*row[:3], 1 - row[3])
    return tuple(changed)


def restore(before, tables, mode, q11):
    """Use only the permitted retained state, the edit index and q11."""
    if len(tables) == 1:
        return before + (1 - 2 * tables[0][3]) * q11
    old = 2 * tables[0][3] + tables[1][3]
    after = list(before)
    after[old] -= q11
    after[old ^ (2 >> mode)] += q11
    return tuple(after)


def decisions(masses):
    if isinstance(masses, int):
        return {"single": int(2 * masses > DEN)}
    # H and J numerators over the common denominator 2 * DEN.
    h = [2 * masses[a] + masses[a ^ 1] + masses[a ^ 2] for a in range(4)]
    j = [2 * p for p in masses]
    return {
        rule: max(range(4), key=lambda a: (utility[a], h[a], j[a], -a))
        for rule, utility in (
            ("H", h),
            ("J", j),
            ("balanced", [h[a] + j[a] for a in range(4)]),
        )
    }


def witness(tables, mode, before, alternatives):
    return {
        "tables": tables,
        "editedTableIndex": mode,
        "before": before,
        "alternatives": [
            {"latent": law, "after": after, "actions": decisions(after)}
            for after, law in alternatives.items()
        ],
    }


def study(layouts, rules):
    states = ambiguous_states = groups = cases = ambiguous = maximum = 0
    distribution_errors = action_errors = 0
    distribution_witness = None
    actions = {
        rule: {"ambiguousGroups": 0, "maxDistinct": 0, "witness": None}
        for rule in rules
    }
    for tables in layouts:
        # Group without q11. The edit is an instruction, not a stored bit.
        by_output = defaultdict(list)
        for law in simplex():
            by_output[project(law, tables)].append(law)
        states += len(by_output)
        for before, laws in by_output.items():
            any_ambiguous = False
            for mode in range(len(tables)):
                groups += 1
                changed = flip(tables, mode)
                outputs = {}
                choices = {rule: {} for rule in rules}
                for law in laws:
                    cases += 1
                    after = project(law, changed)
                    selected = decisions(after)
                    recovered = restore(before, tables, mode, law[3])
                    distribution_errors += after != recovered
                    action_errors += selected != decisions(recovered)
                    outputs.setdefault(after, law)
                    for rule, action in selected.items():
                        choices[rule].setdefault(action, (after, law))
                if len(outputs) > 1:
                    ambiguous += 1
                    any_ambiguous = True
                if len(outputs) > maximum:
                    maximum = len(outputs)
                    distribution_witness = witness(tables, mode, before, outputs)
                for rule, options in choices.items():
                    summary = actions[rule]
                    if len(options) > 1:
                        summary["ambiguousGroups"] += 1
                    if len(options) > summary["maxDistinct"]:
                        summary["maxDistinct"] = len(options)
                        if len(options) > 1:
                            summary["witness"] = witness(
                                tables, mode, before, dict(options.values())
                            )
            ambiguous_states += any_ambiguous
    if cases != comb(DEN + 3, 3) * sum(map(len, layouts)):
        raise ArithmeticError("Incomplete simplex or edit coverage")
    if distribution_errors or action_errors:
        raise ArithmeticError("q11 reconstruction failed")
    # Each distinct corrected law needs a separate codeword within its group.
    # A stored q11 works for either edit and bounds this number by DEN + 1.
    if maximum != DEN + 1:
        raise ArithmeticError("No witness attaining the q11 upper bound")
    return {
        "retainedStates": states,
        "ambiguousStates": ambiguous_states,
        "groups": groups,
        "cases": cases,
        "ambiguousDistributions": ambiguous,
        "maxDistinctDistributions": maximum,
        "extraBits": (maximum - 1).bit_length(),
        "distributionWitness": distribution_witness,
        "actions": actions,
        "withQ11": {
            "checked": cases,
            "distributionErrors": distribution_errors,
            "actionErrors": action_errors,
        },
    }


def report():
    single = [((*row, bit),) for row, bit in product((FIRST, *SECONDS), range(2))]
    joint = [
        ((*FIRST, a), (*second, b))
        for second, a, b in product(SECONDS, range(2), range(2))
    ]
    return {
        "denominator": DEN,
        "order": ["00", "01", "10", "11"],
        "groupUnit": "retained tables and output, per edited table index",
        "single": study(single, ("single",)),
        "joint": study(joint, ("H", "J", "balanced")),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
