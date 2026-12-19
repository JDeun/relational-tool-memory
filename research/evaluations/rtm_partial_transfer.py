"""Transfer only the common parent of plausible transformations into the new context."""

import rtm_duration_recall as dr
import rtm_timing_factors as factors
import torch

from rtm_model.revision_memory import PARENT


def transitions(prior, parent=PARENT):
    n = len(prior)
    same = parent[:, None] == parent
    different = ~torch.eye(n, dtype=torch.bool)
    independent = prior.expand(n, n)
    kernels = {"independent": independent}
    for name, allowed in (("parent", same), ("different", different), ("partial", same & different)):
        weights = independent * allowed
        available = weights.sum(1, keepdim=True) > 0
        weights = torch.where(available, weights, independent)
        matrix = 0.9 * weights / weights.sum(1, keepdim=True) + 0.1 * independent
        torch.testing.assert_close(matrix.sum(-1), torch.ones_like(prior), atol=1e-12, rtol=0)
        assert (matrix > 0).all()
        kernels[name] = matrix
    return kernels


def policies(prior, first, logs):
    yield "original", dr.duration(first, prior, logs, 1, 1 / 32, 1 / 8, 0.5)
    for key, matrix in transitions(prior).items():
        yield key, dr.duration(first, matrix, logs, 4, 1 / 32, 1 / 4, 0.25, waiting_phases=1)


def main():
    torch.set_num_threads(1)
    weights = dr.RevisionWeights.load(dr.plan.WEIGHTS)
    rows = {str(run): factors.evaluate(weights, run, policies) for run in factors.TRIALS}
    comparison = {
        name: {ref: factors.aggregate(rows, name, ref) for ref in ("original", "independent")}
        for name in ("parent", "different", "partial")
    }
    dr.print_report(
        {
            "run": 717,
            "cases": 10240,
            "primary": "partial",
            "results": rows,
            "comparisons": comparison,
            "replayPass": all(record["pass"] for record in comparison["partial"].values()),
        }
    )


if __name__ == "__main__":
    main()
