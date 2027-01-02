"""R3569–3576. Bound four- and eight-way post-reply reliability multipliers."""

import json
from fractions import Fraction

import numpy as np
import rtm_carry_online_budget_conflict as prior
import torch

factor = prior.factor
SOURCE = factor.ROOT / "rtm-autoresearch-3568-conflict.json"
FAMILIES = ("corrected", "observed", "both")


def split(panel, cross, steps, flips, weights):
    # Use the sixth verified reply only. Its label is inaccessible before arrival.
    arrival = steps[:, 5, None, None] + 2
    time = np.arange(64)
    live = time >= arrival
    corrected = live & (((flips[..., None] >> 5) & 1) != 0)
    seen = time >= steps[:, 6, None, None]
    assert not np.where(live, 0, panel[2] - panel[1]).any()
    assert not np.where(live, 0, cross - panel[1]).any()
    assert not np.where(live, 0, corrected).any()
    masks = [
        (corrected.astype(int), 2),
        (seen.astype(int), 2),
        (2 * corrected + seen, 4),
    ]
    tables = [np.zeros((len(weights), 7, 1 + 4 * k)) for _, k in masks]
    for t in range(2):
        coeff, _ = prior.coefficients(panel, cross, t)
        assert not np.where(live, 0, coeff).any()
        w = np.stack([z[t] for z in weights]) / (2 * 256 * 64)
        for table, (codes, k) in zip(tables, masks, strict=True):
            table[:, :, 0] += np.einsum("whp,mhpt->wm", w, coeff[:, 0])
            for j in range(k):
                # Preserve the order (conflict, other) inside each factor cell.
                sums = np.einsum(
                    "whp,mchp->wmc", w, (coeff[:, 1:] * (codes == j)).sum(-1)
                )
                table[:, :, 1 + 2 * j : 3 + 2 * j] += sums[:, :, :2]
                table[:, :, 1 + 2 * k + 2 * j : 3 + 2 * k + 2 * j] += sums[:, :, 2:]
    return tables


def verify(item):
    # A supporting plane to the weighted sum must have zero outward gain
    # along every box-feasible direction at the proposed maximizer.
    x = list(map(Fraction, item["rates"]))
    w = list(map(Fraction, item["weights"]))
    rows = [list(map(Fraction, v)) for v in item["coefficients"]]
    assert min(x) >= 0 and max(x) <= 1 and min(w) >= 0 and sum(w) == 1
    values = []
    for r in rows:
        b, a = r[1 : len(x) + 1], r[len(x) + 1 :]
        assert min(a) >= 0
        values.append(
            r[0] + sum(u * t - v * t * t for u, v, t in zip(b, a, x, strict=True))
        )
    for j, t in enumerate(x, 1):
        grad = sum(
            z * (r[j] - 2 * t * r[j + len(x)]) for z, r in zip(w, rows, strict=True)
        )
        assert grad * (1 - t) <= 0 and -grad * t <= 0
    lower = min(values)
    upper = sum(a * b for a, b in zip(values, w, strict=True))
    assert list(map(Fraction, item["bounds"])) == [lower, upper]
    assert item["excluded"] == (upper <= 0)
    assert 0 <= upper - lower < Fraction(1, 10**14)


def report():
    assert (
        factor.seal.sha(SOURCE)
        == "15ebc3b777a4ec53a2c4a9560bd1c77afa71bd21d23049856d9e7bf75a85cafc"
    )
    ref = json.loads(SOURCE.read_text())
    trials = []
    for r, panel in enumerate(prior.study.prior.panels()):
        assert panel[0] == factor.RUNS[r]
        num, lock = factor.alignment.SOURCES[r]
        src = factor.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert factor.seal.sha(src) == lock
        with np.load(src) as f:
            steps, flips = f["steps"], f["flips"]
        np.testing.assert_array_equal(steps[:, 6], panel[5])
        weights = [panel[3]]
        if r == 2:
            with np.load(prior.study.prior.reader.PATH) as f:
                err = f["grid"][..., 5, 0]
            weights.append(
                np.stack(
                    [prior.study.old.reweight(err[t], panel[3][t]) for t in range(2)]
                )
            )
        trials.append(
            split(panel, prior.study.cross_predictions(r), steps, flips, weights)
        )
    output = {}
    errors = []
    for i, kind in enumerate(("all", "omitted")):
        results = {}
        for j, name in enumerate(FAMILIES):
            rows = np.stack(
                [terms[j][i if r == 2 else 0] for r, terms in enumerate(trials)]
            )
            for r, n in enumerate(factor.RUNS):
                rows[r, :, 0] -= ref["trials"][str(n)][
                    "omittedCutoff" if i and r == 2 else "cutoff"
                ]
            methods = {}
            for key, table in zip(prior.NAMES, rows.transpose(1, 0, 2), strict=True):
                base = ref["certificates"][kind][key]
                collapsed = np.column_stack(
                    [
                        table[:, 0],
                        table[:, 1:].reshape(3, 2, -1, 2).sum(2).reshape(3, 4),
                    ]
                )
                errors.append(abs(collapsed - base["coefficients"]).max())
                witness = prior.minimax.certificate(table)
                verify(witness)
                assert witness["upper"] >= base["lower"] - 1e-15
                if j == 2:
                    assert (
                        witness["upper"]
                        >= max(results[k][key]["lower"] for k in FAMILIES[:2]) - 1e-15
                    )
                methods[key] = witness
            results[name] = methods
        output[kind] = results
    assert len(errors) == 42 and max(errors) < 1e-15
    return {
        "run": 3576,
        "source": factor.seal.sha(SOURCE),
        "certificates": output,
        "maxError": float(max(errors)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
