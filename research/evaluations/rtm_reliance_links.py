"""Form write magnitudes from 16 calibration-independent training tools."""

import numpy as np
import rtm_exemplar_fit as fit
from rtm_context_policy import unit


def relation_features(notes, note_h, inputs):
    if (
        notes.shape != (64, 4)
        or note_h.shape[:2] != (64, 4)
        or inputs.shape != (*note_h.shape[:2], 2, note_h.shape[-1])
    ):
        raise ValueError("Expected training, calibration and new displays")

    def sim(x):
        c = unit(x - x[:16].mean(axis=(0, 1)))
        return c @ c.transpose(0, 2, 1)

    columns = np.stack(
        [
            fit.chars(notes),
            sim(note_h.astype(float)),
            sim(inputs.astype(float).mean(2)),
        ],
        axis=-1,
    )
    z = columns[:, np.arange(4)[:, None], fit.OTHER]
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite relation feature")
    return z - z.mean(-2, keepdims=True)


def learn(z, training):
    if (
        z.shape != (64, 4, 3, 3)
        or training.shape != (16, 4)
        or training.dtype != bool
        or not (training.sum(1) == 2).all()
    ):
        raise ValueError("Only binary training assignments")
    y = np.where(training[:, :, None] == training[:, fit.OTHER], 1.0, -1.0).ravel()
    x = z[:16].reshape(len(y), 3)
    scale = np.sqrt(np.mean(x**2, axis=0))
    if not (scale > 0).all():
        raise ValueError("Degenerate train features")
    x = x / scale
    beta = np.linalg.solve(x.T @ x + 0.1 * len(y) * np.eye(3), x.T @ y)
    related = np.clip((z / scale) @ beta, -1.0, 1.0)
    return {"pairFeatures": z, "pairScale": scale, "pairBeta": beta, "related": related}


def direct(x):
    """Unchanged five-feature context prior on the 64 tools."""
    note = x["noteH"].astype(float)
    center = unit(note - note[:16].mean((0, 1)))
    prompt = x["mlpInput"].astype(float).mean(2)
    context = unit(prompt - prompt[:16].mean((0, 1)))
    error = unit(x["errorH"])
    sim = unit(note) @ (error[:, 0] - error[:, 1])[..., None]
    return np.stack(
        [
            fit.margin(x["logits"].astype(float)) @ fit.SIGN.T,
            fit.pair_score(fit.chars(x["notes"])),
            fit.pair_score(center @ center.transpose(0, 2, 1)),
            fit.pair_score(context @ context.transpose(0, 2, 1)),
            sim[..., 0] @ fit.SIGN.T,
        ],
        axis=-1,
    )
