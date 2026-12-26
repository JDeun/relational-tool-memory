"""R6744. Test instruction gating and the added value of internal writes separately."""

import numpy as np
import rtm_repair_gatehold_data as data

io, PINS, REG = data.io, data.PINS, data.REG
DEST = data.file(6744, "decision")
GATES = ("ridge", "lexical", "raw", "on", "off")
HEADS = ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty")
EPS = 1e-12


def decide(fresh, correct, ordinary):
    """Apply every mandatory threshold to the ridge gate, without gate selection."""
    if (
        fresh.shape != (2, 2, 5, 7, 4, 2, 4)
        or correct.shape != (2, 3, 2, 2)
        or ordinary.shape != (2, 5)
        or not np.isfinite(fresh).all()
        or (fresh < 0).any()
        or (fresh > 1).any()
        or not np.isin(correct, np.arange(9)).all()
        or not np.isin(ordinary, np.arange(25)).all()
    ):
        raise ValueError("Invalid gatehold metrics or instruction counts")
    # Model, seed, reader, condition, population, metric. A direct competitor
    # must use one reader for the entire cell, under the same ridge decision.
    v = fresh[:, :, 0].astype(np.float64, copy=False)
    candidate = v[:, :, 1]
    recovery = v[..., 0]
    best = recovery[:, :, 2:6].max(2)
    lead = candidate[..., 0, None] - np.stack(
        (recovery[:, :, 0], best, recovery[:, :, 6]), -1
    )
    passed = np.concatenate(
        (
            lead >= np.array([0.03, 0.01, 0.01]) - EPS,
            candidate[..., 1, None] <= 0.01 + EPS,
        ),
        -1,
    )
    intent = (correct[:, 0] >= 7).all((1, 2))
    general = ordinary[:, 0] == 0
    # No averaging across the two seeds, conditions or populations for admission.
    mandatory = passed[:, :, :2].all((1, 2, 3))
    gate = intent & general & mandatory[:, 0] & mandatory[:, 3]
    superiority = mandatory[:, 1] & mandatory[:, 2]
    model = gate & superiority

    # Only the descriptive predictions use means across mandatory cells.
    mean = fresh[:, :, :, 1, :2].mean((1, 3, 4), dtype=np.float64)
    raw_reduction = mean[:, 2, 1] - mean[:, 0, 1]
    lexical = mean[:, 1, 1] - mean[:, 0, 1]
    tangent = recovery[:, :, 1, :2] - recovery[:, :, 4, :2]
    return {
        "lead": lead,
        "pass": passed,
        "intentPass": intent,
        "generalPass": general,
        "gateModelPass": gate,
        "gateScreen": np.asarray(gate.all()),
        "superiorityPass": superiority,
        "modelPass": model,
        "screen": np.asarray(model.all()),
        "mean": mean,
        "rawReduction": raw_reduction,
        "lexicalReduction": lexical,
        "lexicalRecovery": mean[:, 0, 0] - mean[:, 1, 0],
        "lexicalAccuracy": (correct[:, 0].mean((1, 2)) - correct[:, 1].mean((1, 2)))
        / 8,
        "tangentLead": tangent,
        "predictions": np.array(
            [
                (raw_reduction > EPS).all(),
                (lexical > EPS).any() and (lexical < -EPS).any(),
                (tangent < 0.01 - EPS).any(),
            ]
        ),
    }


def report():
    io.load(data.file(6743, "verify"), PINS[6743])
    score = io.load(data.file(6742, "score"), PINS[6742])
    return {
        "run": 6744,
        "registration": REG,
        "sources": [PINS[n] for n in (6742, 6743)],
        "gates": GATES,
        "heads": HEADS,
        "layout": (
            "Ridge lead by model, seed, condition and population versus off, "
            "best same-gate direct and empty. Pass adds literal loss over all "
            "text questions. GateModelPass requires 7/8 per language and role, "
            "zero general activations, off gain >= 0.03 and loss <= 0.01 for "
            "every strong and irregular cell. SuperiorityPass requires gains "
            ">= 0.01 over direct and empty in those cells. ModelPass combines "
            "both. GateScreen and screen require both models. Mean by model, "
            "gate and metric uses the internal reader in mandatory cells. "
            "Reductions compare mean literal loss with raw and lexical gates. "
            "LexicalRecovery and lexicalAccuracy are ridge minus lexical for "
            "recovery and instruction accuracy. Predictions test lower literal "
            "loss than raw on both models, opposite loss differences versus "
            "lexical across models (ties excluded), and at least one mandatory "
            "cell missing the shared tangent gain threshold."
        ),
    }, decide(score["fresh"], score["correct"], score["ordinary"])


if __name__ == "__main__":
    io.save(DEST, *report())
