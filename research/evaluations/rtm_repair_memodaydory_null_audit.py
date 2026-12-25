"""Supplemental training diagnostics. The frozen primary ranking is immutable."""

import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_null_fit import operators
from rtm_repair_memodaydory_site_fit import crossfit

REG = "47f45b9ae9a80e3d3557ce8588b2a86eba17d389"
ZERO = 1e-12


def counts(bits, target):
    return (bits == target).sum(axis=1).tolist()


def row_order(layout):
    # Explicitly look up each scenario's four slots in the original batch.
    if layout.shape != (8, 4) or sorted(layout.ravel()) != list(range(32)):
        raise ValueError("Unexpected assignment")
    rows = []
    for i in range(32):
        b, j = np.argwhere(layout == i)[0]
        rows.extend([int(8 * b + 2 * j), int(8 * b + 2 * j + 1)])
    return np.asarray(rows).reshape(8, 8)


def prefixes(raw, replace):
    indices = ([8] if replace else [0]) + list(range(1, 8))
    out = []
    for j in range(53):
        out.append(
            {
                "ns": sum(int(raw["ns"][i, j]) for i in indices),
                "peakBytes": max(int(raw["peak"][i, j]) for i in indices),
                "extraBytes": max(
                    int(raw["peak"][i, j]) - int(raw["baseline"][i]) for i in indices
                ),
            }
        )
    return out


def room(trace, j):
    return all(trace[-1][key] > trace[j][key] for key in ("peakBytes", "extraBytes"))


def sensitivity(trace, sites):
    first = {
        k: next(i for i, x in enumerate(trace) if x[k] == trace[-1][k])
        for k in ("peakBytes", "extraBytes")
    }
    eligible = [j for j in range(42) if room(trace, j)]
    ranked = sorted(
        (j for j in eligible if sites[j]["relation"]["correct"] >= 24),
        key=lambda j: (
            -sites[j]["relation"]["correct"],
            -sites[j]["answer"]["correct"],
            j,
        ),
    )
    return {
        "prefixes": trace,
        "firstPeak": first,
        "roomBefore42": eligible,
        "ranked": ranked,
    }


def permutation_maximum(blocks, truth):
    """Exact enumeration including identity and repeated patterns; scores use no self block."""
    n, width = truth.shape
    if truth.dtype != np.bool_ or n < 2 or n > 8 or not width:
        raise ValueError("Invalid grouped labels")
    if not blocks:
        return None
    index = np.array(list(permutations(range(n))))
    truth_rows = truth[index].reshape(len(index), n * width)
    y = 2.0 * truth_rows - 1.0
    maxima = np.zeros(len(index), dtype=np.int64)
    natural = []
    for block in blocks:
        if block.shape != (n * width, n * width) or not np.isfinite(block).all():
            raise ValueError("Invalid relation operator")
        for i in range(n):
            group = slice(i * width, (i + 1) * width)
            if np.any(block[group, group]):
                raise ValueError("Own-scenario response used")
        scores = y @ block.T
        hits = ((scores > ZERO) == truth_rows).sum(axis=1)
        natural.append(int(hits[0]))
        np.maximum(maxima, hits, out=maxima)
    top = int(maxima[0])
    return {
        "orders": len(index),
        "equalToOriginalTarget": int((truth_rows == truth_rows[0]).all(1).sum()),
        "naturalHitsInSiteOrder": natural,
        "observedMaximum": top,
        "maximumHistogram": np.bincount(maxima, minlength=n * width + 1).tolist(),
        "atLeastObserved": int((maxima >= top).sum()),
        "strictlyHigher": int((maxima > top).sum()),
    }


def agreement(actual, reference, declared, truth):
    if (
        actual.shape != truth.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(reference).all()
    ):
        raise ArithmeticError("Invalid fold scores")
    a = counts(actual > 0, truth)
    b = counts(reference > 0, truth)
    if declared != {"byScenario": b, "correct": sum(b)}:
        raise ArithmeticError("Frozen counts differ")
    return {
        "byScenario": a,
        "correct": sum(a),
        "nearZero": int((abs(actual) <= ZERO).sum()),
        "maxError": float(abs(reference - actual).max()),
        "signDifferences": int(((reference > 0) != (actual > 0)).sum()),
    }


def analyze(raw, layout, truth, primary):
    rows = row_order(layout)
    if rows.tolist() != primary["scenarioRows"]:
        raise ValueError("Assignment inversion mismatch")
    trace = prefixes(raw, False)
    sites = primary["sites"]
    if len(sites) != 52 or trace[-1] != primary["full"]:
        raise ValueError("Training trace mismatch")
    for j, site in enumerate(sites):
        if (
            site["layer"] != j
            or trace[j] != site["prefix"]
            or site["savingUpperBound"]
            != {k: trace[-1][k] - v for k, v in trace[j].items()}
        ):
            raise ValueError("Prefix cost mismatch")
    main = sensitivity(trace, sites)
    if (
        main["ranked"] != primary["rankedCandidates"]
        or bool(main["ranked"]) != primary["passed"]
    ):
        raise ValueError("Original ranking disagreement")
    repeat = sensitivity(prefixes(raw, True), sites)
    y = truth.ravel()[rows]
    same = y[:, ::2] == y[:, 1::2]
    prior = (2 * (int(same.sum()) - same.sum(1)) > 28)[:, None]
    majority = counts(np.broadcast_to(prior, same.shape), same)
    projection = []
    tests = []
    for j, site in enumerate(sites):
        h = raw["states"][:8, j]
        a, r = operators(h, layout)
        estimate = (a @ (2.0 * y.ravel() - 1)).reshape(8, 8)
        relation = (r @ (2.0 * same.ravel() - 1)).reshape(8, 4)
        s, t, _ = crossfit(h.reshape(64, -1)[rows], y)
        joint = (s[:, ::2] > 0) == (s[:, 1::2] > 0)
        tests.append(
            {
                "layer": j,
                "answer": agreement(estimate, s, site["answer"], y),
                "relation": agreement(relation, t, site["relation"], same),
                "relationFromIndividualByScenario": counts(joint, same),
                "relationFromIndividual": int((joint == same).sum()),
            }
        )
        if j in main["roomBefore42"]:
            projection.append(r)
    concordant = all(
        v[k]["maxError"] <= 1e-9 and v[k]["signDifferences"] == 0
        for v in tests
        for k in ("answer", "relation")
    )
    return {
        "primaryResources": main,
        "replaceFirstBatch": repeat,
        "matches": concordant,
        "majorityByScenario": majority,
        "majority": sum(majority),
        "scores": tests,
        "samePairs": int(same.sum()),
        "permutation": permutation_maximum(projection, same),
    }


def audit(folder, seal):
    import rtm_repair_memodaydory_site_score as frozen
    from rtm_repair_memodaydory_slope_prepare import SEEDS, design, targets

    def read(k):
        return json.loads((folder / (k + ".json")).read_text())

    primary = read("site_scores")
    child = read("site_children")
    if child["seal"] != seal or set(child["children"]) != {
        f"{prefix}-{i}.npz" for prefix in ("profile", "endpoint") for i in range(9)
    }:
        raise ValueError("Expected all child checks")
    if primary["manifest"]["seal"] != seal or frozen.audit(folder, seal) != primary:
        raise ValueError("Verify frozen training results first")
    if (primary["tokens"], primary["paddedTokens"]) != (3418, 3848):
        raise ValueError("Unexpected token budget")
    raw = io.load(folder / "sites.json", seal)
    layout = design(SEEDS[0])[1]
    truth = targets(SEEDS[0])[0]
    return {
        "registration": REG,
        "trainingSeal": seal,
        "trainingOnly": True,
        **analyze(raw, layout, truth, primary),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
