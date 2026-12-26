"""R5625. Chain independent hazard calibration and past-source trust on matched evidence."""

import json
from contextlib import ExitStack

import numpy as np
import rtm_carry_online_budget_confirmation_source_hazard as ref
import rtm_carry_online_budget_confirmation_source_marginal as scoring

io, shift = ref.io, ref.shift
REG = "dea73cd94af63bcfa2ca4d999adc172dee91f14f"
INPUTS = (
    shift.DEST,
    ref.DEST,
    ref.DEST.with_name("rtm-autoresearch-5624-confirmation-source-hazard-fit.json"),
)
LOCKS = (
    "e7625c9c717b8fd637c67d23c5d62774e62c1c792d5d359f8e641026163c0a43",
    "8b7ad92d37b2d1b8929733eeaa53e27314e0f9ee54167ce3cf24bcbafd021082",
    "111a9801f744441ef0e4ed50ae4046ed7d57d6625edf256d3d3539ed9dab689f",
)
DEST = ref.DEST.with_name("rtm-autoresearch-5625-confirmation-source-chain.json")
RAW = DEST.with_suffix(".npz")
# First component estimates source type, second estimates risk.
ARMS = (
    "internal-internal",
    "counts-counts",
    "internal-counts",
    "counts-internal",
    "off",
    "exact",
    "known",
)
GATES = ("improved", "beatsThree", "pass")
PAIRS = ((0, 0), (6, 6), (0, 6), (6, 0), (7, 7))


def qualify(scores, failed):
    if scores.shape[1:] != (4, 10, 7, 5):
        raise ValueError(
            "Expected four budgets by ten laws, seven arms and five metrics"
        )
    # Same length, equal weights for both true hazard values.
    risk = scores[..., 0].reshape(len(failed), 4, 2, 5, 7).mean(axis=2)
    end = risk[:, -1, :, 0]
    gain = risk[:, 0, :, 0] - end
    improve = (~failed) & (gain > 0).all(1) & (end < risk[:, -1, :, 4]).all(1)
    stronger = (~failed) & (end[..., None] < risk[:, -1, :, 1:4]).all((1, 2))
    return np.stack([improve, stronger, improve & stronger], axis=1), gain


def pair(logits, hazards):
    return logits[:, [i for i, j in PAIRS]], hazards[:, [j for i, j in PAIRS]]


def run(name, laws, old, oracle, new):
    failed = old[name + "_failed"] | new[name + "_failed"]
    x, h = pair(old[name + "_logits"], new[name + "_hazards"])
    np.testing.assert_array_equal(x[:, 4], 0)
    np.testing.assert_allclose(h[..., 0], 0.1625, atol=1e-15, rtol=0)
    scores = np.empty((64, 4, 10, len(ARMS), len(scoring.FIELDS)))
    for j, m in enumerate(ref.SIZES):
        w, _, estimate = ref.posterior(m)
        np.testing.assert_allclose(
            estimate, oracle[f"estimate_{m}"], atol=1e-15, rtol=0
        )
        hz = h[..., new["keys"][:, 0] == m]
        for i, law in enumerate(laws):
            idx = ref.RISKS.index(shift.CELLS[i][0])
            values = scoring.marginal(x, law, hz, w[idx])
            np.testing.assert_allclose(
                values[:, 4, 0], law[0]["off"], atol=1e-12, rtol=0
            )
            scores[:, j, i, :5] = values
            scores[:, j, i, 5:] = oracle[f"cells_{m}"][i, [0, 4]]
        print(name, m, flush=True)
    # Without calibration both hazard heads give the same prior.
    np.testing.assert_array_equal(scores[:, 0, :, 0], scores[:, 0, :, 2])
    np.testing.assert_array_equal(scores[:, 0, :, 1], scores[:, 0, :, 3])
    # Blind Bayes floor applies after averaging over hazards, not per hazard.
    avg = scores[..., 0].reshape(64, 4, 2, 5, len(ARMS)).mean(2)
    if (avg[..., :5] + 1e-12 < avg[..., 5:6]).any():
        raise ArithmeticError("Unexpected gain beyond matched-information optimum")
    flags, gain = qualify(scores, failed)
    counts = dict(zip(GATES, flags.sum(0).tolist(), strict=True))
    report = {
        "counts": counts,
        "failed": int(failed.sum()),
        "improved": counts["improved"] >= 60,
        "pass": counts["pass"] >= 60,
        "gainByLength": gain.mean(0).tolist(),
        "byBudget": scores.mean((0, 2)).tolist(),
        "cells": scores.mean(0).tolist(),
        "perDrawBudgetMeansPercentiles": np.percentile(
            scores.mean(2)[..., 0], [5, 50, 95], axis=0
        ).tolist(),
    }
    return report, {"scores": scores, "flags": flags, "gain": gain, "failed": failed}


def report():
    laws = [shift.population(n, s) for s, n in shift.CELLS]
    doc = {
        "run": 5625,
        "registration": REG,
        "inputs": LOCKS,
        "budgets": ref.SIZES,
        "arms": ARMS,
        "fields": scoring.FIELDS,
        "gates": GATES,
        "laws": [law[0] for law in laws],
        "axes": {
            "scores": "repeat blocks law arm field",
            "cells": "blocks law arm field",
            "byBudget": "blocks arm field",
            "gain": "repeat length. Equal weight per actual hazard. Internal Brier at 0 minus 256 blocks.",
            "armOrder": "source-hazard, off removes source history, exact uses calibration, known observes true risk",
            "transitionError": "probability of at least one wrong mean threshold, over calibration outcomes",
        },
    }
    raw = {}
    with ExitStack() as stack:
        data = []
        for p, lock in zip(INPUTS, LOCKS, strict=True):
            if (
                io.sha(p) != lock
                or io.sha(p.with_suffix(".npz")) != json.loads(p.read_text())["raw"]
            ):
                raise ValueError("Unexpected upstream results")
            data.append(stack.enter_context(np.load(p.with_suffix(".npz"))))
        np.testing.assert_array_equal(data[2]["keys"], ref.KEYS)
        np.testing.assert_array_equal(data[2]["arms"], shift.ARMS)
        np.testing.assert_array_equal(data[0]["arms"], shift.ARMS)
        for name in shift.MODELS:
            doc[name], out = run(name, laws, *data)
            raw.update({name + "_" + k: v for k, v in out.items()})
    np.testing.assert_allclose(
        raw["qwen_scores"][..., 1, :],
        raw["gemma_scores"][..., 1, :],
        atol=1e-12,
        rtol=0,
    )
    doc["joint"] = dict(
        zip(
            GATES, (raw["qwen_flags"] & raw["gemma_flags"]).sum(0).tolist(), strict=True
        )
    )
    for key in ("improved", "pass"):
        doc[key] = all(doc[n][key] for n in shift.MODELS)
    return doc, raw


def save(doc, raw):
    doc["raw"] = io.write_arrays(
        RAW,
        run=5625,
        registration=REG,
        arms=ARMS,
        gates=GATES,
        fields=scoring.FIELDS,
        **raw,
    )
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if DEST.read_text() != data:
        raise ValueError("Reproduction failed")
    print(io.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
