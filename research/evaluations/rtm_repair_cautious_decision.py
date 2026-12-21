"""R6782. Joint admission for cautious use of past repair outcomes."""

import numpy as np
import rtm_repair_allswap_decision as exchange
import rtm_repair_cautious_data as src
import rtm_repair_gatehold_decision as gate

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6782, "decision")
GATES = ("cautious", "lexical", "ridge", "on", "off")
HEADS = gate.HEADS


def decide(fresh, correct, ordinary, correct48, table):
    """Combine the two registered tests for the same model and primary gate."""
    if correct48.shape != (2, 2, 2) or not np.isin(correct48, np.arange(9)).all():
        raise ValueError("Invalid instruction counts for the 48-row reference")
    base = gate.decide(fresh, correct, ordinary)
    swap = exchange.decide(table, held=True)
    # The same recipient's own history must yield the same recovery rate in
    # both evaluations, including gates and heads outside the primary test.
    own = table[..., 0, 0].mean((-2, -1), dtype=np.float64)
    np.testing.assert_allclose(own, fresh[..., 0], atol=gate.EPS, rtol=0)
    calibration = base["gateModelPass"] & swap["modelPass"]
    text = base["pass"][:, :, :2, :, 3].all((1, 2, 3)) & swap["check"][..., 1].all(1)
    model = calibration & base["superiorityPass"]
    # Descriptive forecasts only. The unshifted 80-row gate is index 2.
    reduction = base["mean"][:, 2, 1] - base["mean"][:, 0, 1]
    missed = (correct[:, 0, :, 0] < 7).any(axis=1)
    return {
        "correct": correct,
        "correct48": correct48,
        "ordinary": ordinary,
        "lead": base["lead"],
        "directLead": base["lead"][..., 1],
        "pass": base["pass"],
        "intentPass": base["intentPass"],
        "generalPass": base["generalPass"],
        "gateModelPass": base["gateModelPass"],
        "mean": base["mean"],
        "ridgeReduction": reduction,
        "missedRecovery": missed,
        "swapMean": swap["mean"],
        "swapWorst": swap["worst"],
        "swapCheck": swap["check"],
        "swapModelPass": swap["modelPass"],
        "textPass": text,
        "calibrationPass": calibration,
        "calibrationScreen": np.asarray(calibration.all()),
        "superiorityPass": base["superiorityPass"],
        "modelPass": model,
        "screen": np.asarray(model.all()),
        "predictions": np.array(
            [
                (reduction > gate.EPS).any(),
                missed.any(),
                (~base["superiorityPass"]).all(),
            ]
        ),
    }


def report():
    io.load(src.file(6781, "verify"), PINS[6781])
    score = io.load(src.file(6780, "score"), PINS[6780])
    return {
        "run": 6782,
        "registration": REG,
        "sources": [PINS[6780], PINS[6781]],
        "gates": GATES,
        "heads": HEADS,
        "layout": (
            "Correct by model, selective gate, language and role (recovery, text). "
            "Correct48 is descriptive only. Lead by model, seed, condition and population "
            "against off, strongest same-gate direct and empty. Pass adds text loss. "
            "GateModelPass requires at least 7/8 per language and role, zero ordinary "
            "activations, off gain >= 0.03 and loss <= 0.01 in all strong and irregular "
            "cells. Mean is the internal reader over those cells by model, gate and metric. "
            "SwapMean and swapWorst by model, seed, gate and head end in own, exchanged, "
            "gain and text flip for the mean, gain and text flip for the separate extrema. "
            "SwapCheck tests cautious internal gain >= 0.001 and text flip <= 0.01 under "
            "the worst allowed matchings for each seed. TextPass combines both text limits. "
            "CalibrationPass requires gate and swap tests. ModelPass also requires at least "
            "0.01 recovery gain over both direct and empty in every mandatory cell. Screens "
            "require both models. Predictions test lower mean text loss than unshifted "
            "80-row ridge on at least one model, failure of the recovery instruction "
            "threshold on at least one model, and neither model passing superiority."
        ),
    }, decide(
        score["fresh"],
        score["correct"],
        score["ordinary"],
        score["correct48"],
        score["table"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
