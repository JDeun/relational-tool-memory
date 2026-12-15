"""Verify exact updates and the information available from censored parser evidence."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import rtm_learned_staged_policy as study
import rtm_staged_relation_prior as memory

RUN = 595


def protocol(approval, budget):
    observed = tuple(point for point in range(4) if not (approval >> point) & 1)
    skipped = tuple(point for point in range(4) if (approval >> point) & 1)
    events = []
    for count in range(min(len(skipped), budget) + 1):
        for extra in combinations(skipped, count):
            cells = (*observed, *extra)
            bitmask = sum(1 << point for point in cells)
            for outcome in np.unique(memory.MASKS & bitmask):
                events.append((memory.MASKS & bitmask) == outcome)
    return np.array(events, dtype=np.float64), len(skipped)


def ranks():
    report = {}
    for approval in range(16):
        for budget in range(5):
            observations, skipped = protocol(approval, budget)
            rank = int(np.linalg.matrix_rank(observations))
            expected = 2 ** (4 - skipped) * sum(comb(skipped, k) for k in range(min(skipped, budget) + 1))
            assert rank == expected
            by_budget = report.setdefault(str(skipped), {})
            assert by_budget.setdefault(str(budget), rank) == rank
    return report


def counterexample():
    matched = memory.CELLS[:, 0] == memory.CELLS[:, 1]
    uniform = np.full(16, 1 / 16)
    coupled = .1 * uniform + .9 * matched / matched.sum()
    single, _ = protocol(15, 1)
    paired, _ = protocol(15, 2)
    np.testing.assert_allclose(single @ uniform, single @ coupled, rtol=0., atol=1e-14)
    assert np.max(abs(paired @ uniform - paired @ coupled)) > .20
    pending = memory.write((1, 1, 1, 1), ((0, 1),))
    later = [memory.probability(np.tile(prior, (16, 1)), pending, 1) for prior in (uniform, coupled)]
    assert abs(later[1] - later[0] - .45) < 1e-12
    return {"singleDiagnosticObservableMaxDifference": float(np.max(abs(single @ uniform - single @ coupled))),
            "twoDiagnosticObservableMaxDifference": float(np.max(abs(paired @ uniform - paired @ coupled))),
            "parser1AfterParser0Rejects": dict(zip(("uniform", "coupled"), later, strict=True)),
            "brierRegretOnCoupledFromUsingUniform": (later[1] - later[0]) ** 2}


def verify(prior):
    max_update = max_renaming = 0.
    confirmations = 0
    for approval in range(16):
        g = tuple(int(bit) for bit in memory.CELLS[approval])
        for parser in range(16):
            p = tuple(int(bit) for bit in memory.CELLS[parser])
            evidence = tuple((point, p[point]) for point in range(4) if not g[point])
            before = memory.write(g, evidence)
            belief = memory.read(prior, before)
            assert belief[parser] > 0.
            for a in range(4):
                known = memory.probability(prior, before, a)
                if not g[a]:
                    assert abs(known - p[a]) < 1e-12
                    try:
                        memory.write(g, (*evidence, (a, p[a] ^ 1)))
                    except ValueError:
                        confirmations += 1
                    else:
                        raise AssertionError("A contradictory parser result was accepted.")
                else:
                    assert 0. < known < 1.
                    for query in range(4):
                        updated = [memory.probability(prior, memory.write(g, (*evidence, (a, result))), query)
                                   for result in (0, 1)]
                        expected = (1 - known) * updated[0] + known * updated[1]
                        max_update = max(max_update, abs(expected - memory.probability(prior, before, query)))
            for axes in ((0, 1, 2, 3), (0, 2, 1, 3)):
                for flip in range(4):
                    mapping = tuple(point ^ flip for point in axes)
                    remapped = memory.write(tuple(g[point] for point in mapping),
                                             tuple((new, p[old]) for new, old in enumerate(mapping) if not g[old]))
                    for query in range(4):
                        left = memory.probability(prior, before, mapping[query])
                        right = memory.probability(prior, remapped, query)
                        max_renaming = max(max_renaming, abs(left - right))
    assert max(max_update, max_renaming) < 1e-12
    return {"policies": 256, "conflictingWritesRejected": confirmations,
            "maxBranchMarginalError": max_update, "maxFieldRenamingError": max_renaming}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", required=True, type=Path)
    args = parser.parse_args()
    objective = study.distributions(args.prior)["jointStage"]
    result = {"run": RUN, "priorSha256": sha256(args.prior.read_bytes()).hexdigest(), "ranksBySkippedCells": ranks(),
              "indistinguishableUntilPairedInspection": counterexample(), "updateChecks": verify(objective)}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
