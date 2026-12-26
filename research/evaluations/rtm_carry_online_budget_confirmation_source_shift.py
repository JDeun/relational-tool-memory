"""R5622. Frozen single-event logits at new history lengths and switch rates."""

import json
from fractions import Fraction
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_reliability_reference as ref

from research.runtime.rtm_source_reliability import combine

REG = "c7c185f577267fdef77cd57e9b90eeaa71015a93"
LOCK = "6bce52f627dd6b03c6091c2c6621f377f3ff3ca9fe2a9074f4bb7d86acc5d0e6"
SOURCE_REG = "a6a15a66adb59d08a99c6fe739a34d36579ec74a"
SOURCE = ref.DEST.with_name("rtm-autoresearch-5620-confirmation-source-likelihood.json")
DEST = ref.DEST.with_name("rtm-autoresearch-5622-confirmation-source-shift.json")
RAW = DEST.with_suffix(".npz")
MODELS = ("qwen", "gemma")
ARMS = ("hidden", "preMLP", "coefficients", "write", "raw", "outer", "counts", "off")
DIRECT = ARMS.index("counts")
OFF = ARMS.index("off")
SIZE = 32768
REPEATS = 64
MINIMUM = 60
KEYS = tuple((d, n, k) for d in (0, 1) for n in ref.SIZES for k in range(n + 1))
CELLS = tuple(product((Fraction(1, 8), Fraction(1, 5)), (3, 6, 12, 24, 32)))
MODES = {"matched": None, "ignore": 0.0, "conservative": 0.25}
FIELDS = ("brier", "excess", "falseMass", "missedMass", "transition", "residual")
GATES = ("history", "transition", "combined", "beatsCounts", "pass", "beatsAll")
E, R, Q = np.array(ref.OBS).T
CONFLICT = R != Q
DOWN = CONFLICT & (E == R)
UP = CONFLICT & (E != R)


def forecast(logits, n, k, switch):
    """Apply the frozen success and failure terms, then the assumed hazard."""
    n, k, switch = np.broadcast_arrays(n, k, switch)
    if (
        logits.shape[-1] != 2
        or not np.isfinite(logits).all()
        or not ((0 <= k) & (k <= n)).all()
        or not ((0 <= switch) & (switch <= 0.25)).all()
    ):
        raise ValueError("Invalid additive forecast inputs")
    score = logits[..., :1] * k + logits[..., 1:] * (n - k)
    return 0.7 + 0.2 * (1 - 2 * switch) * np.tanh(score / 2)


def recover(rates, keys):
    """Invert only n=1, stable. Verify all archived keys including n=0."""
    np.testing.assert_array_equal(keys, KEYS)
    if rates.shape[-1] != len(KEYS):
        raise ValueError("Missing archived rates")
    anchors = [KEYS.index((0, 1, k)) for k in (1, 0)]
    single = rates[..., anchors]
    centered = (single - 0.7) / 0.2
    if not ((single > 0.5) & (single < 0.9) & (np.abs(centered) < 1)).all():
        raise ArithmeticError("Noninvertible single-event forecast")
    logits = 2 * np.arctanh(centered)
    d, n, k = np.array(keys).T
    error = float(np.abs(forecast(logits, n, k, 0.25 * d) - rates).max())
    if not error < 1e-8:
        raise ArithmeticError("R5620 additive forecasts did not replay")
    return logits, error


def population(n, switch):
    """Enumerate the true law with rational probabilities independently of forecasts."""
    law = ref.experiment(n, switch)
    counts = law["counts"]
    mass = np.array([[x["mass"] for x in c["rows"]] for c in counts], float)
    target = np.array([[x["target"] for x in c["rows"]] for c in counts], float)
    required = np.array([ref.flips(c["accuracy"]["bayes"]) for c in counts])
    risk = law["risk"]
    bayes = float(risk["bayes"])
    conflict = float(mass[:, CONFLICT].sum())
    if (
        not (mass > 0).all()
        or abs(mass.sum() - 1) >= 1e-12
        or abs(conflict - 0.38) >= 1e-12
        or abs((mass * target * (1 - target)).sum() - bayes) >= 1e-12
        or risk["first"] != Fraction(4, 25)
        or risk["unknown"] != Fraction(84, 589)
    ):
        raise ArithmeticError("Unverified conditional risks or conflict mass")
    summary = {
        "n": n,
        "switch": float(switch),
        "bayes": bayes,
        "first": float(risk["first"]),
        "off": float(risk["unknown"]),
        "conflictMass": conflict,
        "required": np.flatnonzero(required).tolist(),
    }
    return summary, mass, target, required


def score(accuracy, law):
    """Score one true population. Input axes are repeat, arm, writer, rotation, k."""
    summary, mass, target, required = law
    if accuracy.ndim != 5 or accuracy.shape[2:] != (5, 3, len(mass)):
        raise ValueError("Expected 5 writers and 3 rotations at each k")
    p = combine(accuracy[..., None], E, R, Q)
    # Score individuals before averaging writers and rotations.
    brier = (mass * (target * (1 - p) ** 2 + (1 - target) * p**2)).sum((-1, -2))
    excess = (mass * (p - target) ** 2).sum((-1, -2))
    residual = np.abs(brier - summary["bayes"] - excess).max((2, 3))
    if not (residual < 1e-12).all():
        raise ArithmeticError("Conditional risk decomposition failed")

    # Opposite directions must both strictly cross 1/2. Ties retain R.
    down, up = [p[..., take].mean((2, 3, 5)) for take in (DOWN, UP)]
    transition = ((down < 0.5) == required).all(-1) & ((up > 0.5) == required).all(-1)
    reversed_r = np.where(E == R, p < 0.5, p > 0.5)

    def conditional(event):
        return (event.mean((2, 3)) * mass * CONFLICT).sum((-1, -2)) / summary[
            "conflictMass"
        ]

    scores = np.stack(
        (
            brier.mean((2, 3)),
            excess.mean((2, 3)),
            conditional(reversed_r & ~required[:, None]),
            conditional(~reversed_r & required[:, None]),
            transition,
            residual,
        ),
        axis=-1,
    )
    return scores, np.stack((down, up), axis=-1)


def qualify(scores, failed):
    """Same-draw intersection over every cell, preserving all failed fits in metrics."""
    risks = scores[..., 0]
    hidden = risks[:, :, 0]
    valid = ~failed
    history = valid & ((hidden < risks[:, :, OFF]) & (hidden < 0.16)).all(1)
    transition = valid & (scores[:, :, 0, FIELDS.index("transition")] == 1).all(1)
    combined = history & transition
    beats = valid & (hidden < risks[:, :, DIRECT]).all(1)
    all_arms = (hidden[..., None] < risks[:, :, 1:]).all((1, 2))
    return np.stack(
        (history, transition, combined, beats, combined & beats, combined & all_arms),
        axis=-1,
    )


def summarize(scores, flags):
    counts = dict(zip(GATES, flags.sum(0).tolist(), strict=True))
    rows = []
    for x in scores.transpose(1, 0, 2, 3):
        risk = x[:, :, 0]
        delta = risk[:, 0] - risk[:, DIRECT]
        arms = {}
        for name, values in zip(ARMS, x.transpose(1, 0, 2), strict=True):
            arms[name] = dict(
                zip(FIELDS[:4], values[:, :4].mean(0).tolist(), strict=True)
            )
            arms[name]["transition"] = int(values[:, FIELDS.index("transition")].sum())
            arms[name]["hiddenWins"] = int((risk[:, 0] < values[:, 0]).sum())
            arms[name]["hiddenMinusArm"] = float((risk[:, 0] - values[:, 0]).mean())
        rows.append(
            {
                "arms": arms,
                "hiddenMinusCounts": float(delta.mean()),
                "hiddenMinusOff": float((risk[:, 0] - risk[:, OFF]).mean()),
                "hiddenWins": int((delta < 0).sum()),
                "countsWins": int((delta > 0).sum()),
                "maxResidual": float(x[..., -1].max()),
            }
        )
    return {
        "cells": rows,
        "counts": counts,
        "sampleReliable": counts["combined"] >= MINIMUM,
        "pass": counts["pass"] >= MINIMUM,
    }


def study(logits, failed, laws):
    estimates, means, flags = [], [], []
    result = {}
    for mode, assumed in MODES.items():
        scores, decisions = [], []
        for law in laws:
            cell = law[0]
            n = cell["n"]
            hazard = cell["switch"] if assumed is None else assumed
            rate = forecast(logits, n, np.arange(n + 1), hazard)
            values, paired = score(rate, law)
            np.testing.assert_allclose(
                values[:, OFF, 0], cell["off"], atol=1e-12, rtol=0
            )
            scores.append(values)
            decisions.append(paired)
        matrix = np.stack(scores, axis=1)
        eligible = qualify(matrix, failed)
        result[mode] = summarize(matrix, eligible)
        estimates.append(matrix)
        means.append(np.concatenate(decisions, axis=2))
        flags.append(eligible)
    return result, {
        "logits": logits,
        "scores": np.stack(estimates),
        "means": np.stack(means),
        "flags": np.stack(flags),
        "failed": failed,
    }


def report():
    import rtm_carry_online_budget_confirmation_cross_read as io

    source_raw = SOURCE.with_suffix(".npz")
    if io.sha(SOURCE) != LOCK:
        raise ValueError("Unknown R5620 summary")
    previous = json.loads(SOURCE.read_text())
    if (
        previous["run"] != 5620
        or previous["registration"] != SOURCE_REG
        or previous["raw"] != io.sha(source_raw)
        or previous["repeats"] != REPEATS
        or previous["solver"]["gradientLimit"] != 1e-7
    ):
        raise ValueError("Unknown R5620 source")
    laws = [population(n, switch) for switch, n in CELLS]
    keys = [(i, k) for i, (_, n) in enumerate(CELLS) for k in range(n + 1)]
    doc = {
        "run": 5622,
        "registration": REG,
        "source": LOCK,
        "sourceRaw": previous["raw"],
        "size": SIZE,
        "repeats": REPEATS,
        "minimum": MINIMUM,
        "cells": [law[0] for law in laws],
        "models": MODELS,
        "arms": ARMS,
        "modes": MODES,
        "fields": FIELDS,
        "gates": GATES,
        "axes": {
            "logits": "repeat arm writer rotation success/failure",
            "scores": "mode repeat cell arm field",
            "means": "mode repeat arm key down/up. Mean posterior on conflicts.",
            "flags": "mode repeat gate. A failed fit disqualifies that repetition.",
            "failed": "repeat",
            "keys": "key cell/k",
            "mass": "key observation (joint K,E,R,Q)",
            "target": "key observation (P(E=C | K,E,R,Q))",
            "required": "key (exact strict reversal)",
        },
    }
    raw = {
        "keys": np.array(keys),
        "bits": np.array(ref.OBS),
        "mass": np.concatenate([law[1] for law in laws]),
        "target": np.concatenate([law[2] for law in laws]),
        "required": np.concatenate([law[3] for law in laws]),
    }
    with np.load(source_raw) as source:
        for key in ("run", "registration", "arms", "sizes", "fitFields"):
            np.testing.assert_array_equal(source[key], previous[key])
        np.testing.assert_array_equal(source["arms"], ARMS)
        size_index = previous["sizes"].index(SIZE)
        fields = previous["fitFields"]
        for name in MODELS:
            rates = source[name + "_rates"][size_index]
            if rates.shape != (REPEATS, len(ARMS), 5, 3, len(KEYS)):
                raise ValueError("Unexpected rate layout")
            np.testing.assert_array_equal(rates[:, OFF], 0.7)
            logits, error = recover(rates, source["keys"])
            fits = source[name + "_fits"][size_index]
            grad = fits[..., [fields.index(k) for k in ("gradient", "fullGradient")]]
            if not np.isfinite(grad).all():
                raise ArithmeticError("Nonfinite previous gradient")
            failed = grad.max(-1) > previous["solver"]["gradientLimit"]
            np.testing.assert_array_equal(failed, fits[..., fields.index("failed")])
            failed = failed.any((1, 2))
            if failed.sum() != previous[name]["sizes"][size_index]["failedRepeats"]:
                raise ValueError("Unexpected failed fit count")
            result, values = study(logits, failed, laws)
            doc[name] = {
                "replayError": error,
                "failedRepeats": int(failed.sum()),
                **result,
                "sampleReliable": result["matched"]["sampleReliable"],
                "pass": result["matched"]["pass"],
            }
            raw.update({name + "_" + key: value for key, value in values.items()})
    np.testing.assert_allclose(
        raw["qwen_scores"][:, :, :, DIRECT, 0],
        raw["gemma_scores"][:, :, :, DIRECT, 0],
        rtol=0,
        atol=1e-12,
    )
    shared = (raw["qwen_flags"] & raw["gemma_flags"]).sum(1)
    doc["joint"] = {
        mode: dict(zip(GATES, counts.tolist(), strict=True))
        for mode, counts in zip(MODES, shared, strict=True)
    }
    for flag in ("sampleReliable", "pass"):
        doc[flag] = all(doc[name][flag] for name in MODELS)
    return doc, raw


def save(doc, raw):
    import rtm_carry_online_budget_confirmation_cross_read as io

    doc["raw"] = io.write_arrays(
        RAW,
        run=5622,
        registration=REG,
        source=LOCK,
        arms=ARMS,
        cells=[(float(s), n) for s, n in CELLS],
        fields=FIELDS,
        gates=GATES,
        modes=list(MODES),
        **raw,
    )
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    assert DEST.read_text() == data
    print(io.sha(DEST), doc["raw"])
    print("joint", doc["joint"])
    for name in MODELS:
        print(name, {mode: doc[name][mode]["counts"] for mode in MODES})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
