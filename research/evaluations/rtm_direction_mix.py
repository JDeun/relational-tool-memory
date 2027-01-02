"""R5906. External control combining the retrieval signal and direction cosine."""

import numpy as np
import rtm_prefix_blend as blend


def fit(base, tanh, cosine):
    """Fit two RMS-matched coefficients and a calibration scale on development only.

    Inputs already contain half the difference between the two display scores.
    The loss axes are tanh coefficient, cosine coefficient and probability scale.
    """
    rows = [np.asarray(x) for x in (base, tanh, cosine)]
    if any(x.shape != (112,) or x.dtype.kind not in "fiu" for x in rows):
        raise ValueError("Expected three real scores per question")
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite direction scores")

    dev = values[:, : blend.DEV]
    rms = np.sqrt(np.square(dev).mean(axis=1))
    ratio = np.divide(rms[0], rms[1:], out=np.zeros(2), where=rms[1:] > 0)
    grid = blend.BETA
    cal = blend.plan.pred.cal
    scales = np.empty((len(grid), len(grid)))
    loss = np.empty((*scales.shape, 7))

    def combine(x, i, j):
        return x[0] + grid[i] * ratio[0] * x[1] + grid[j] * ratio[1] * x[2]

    for i, j in np.ndindex(scales.shape):
        z = combine(dev, i, j)
        scales[i, j], loss[i, j] = cal.calibrate(
            np.column_stack((z, -z)), blend.plan.pred.Y
        )
    # C order keeps the first registered (tanh, cosine, scale) on exact ties.
    i, j, _ = np.unravel_index(loss.argmin(), loss.shape)
    score = combine(values, i, j)
    scale = scales[i, j]
    if (
        not np.isfinite(score).all()
        or not np.isfinite(rms).all()
        or not np.isfinite(ratio).all()
    ):
        raise ValueError("Direction mixture outside the finite score range")
    p = cal.sigmoid(scale * score[blend.DEV :])
    return {
        "score": score,
        "prob": np.stack((p, 1 - p)),
        "scale": scale,
        "rms": rms,
        "ratio": ratio,
        "beta": grid[[i, j]],
        "loss": loss,
    }
