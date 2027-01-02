"""R8931. Check both historical readers and the conditional edit before scoring."""

import numpy as np
import rtm_repair_memodayanchorread_data as data
import rtm_repair_memodaythin_policy as thin


def _check_gate(raw, prefix, enabled):
    """Audit the chosen and opposing evidence at each recorded probability."""
    shape = (len(enabled), 64, 4)
    gate = thin._array(raw, prefix + "Gate", shape, "biu")
    if not np.isin(gate, (0, 1)).all():
        raise ValueError("Expected binary edit flags")
    a, b, p = (
        thin._array(raw, prefix + suffix, shape).astype(np.float64)
        for suffix in ("A", "B", "P")
    )
    if prefix == "timed" and (a[:3].any() or b[:3].any()):
        raise ValueError("Unexpected middle scores on unprobed methods")
    allowed = (
        np.asarray(enabled)[:, None, None]
        & ((a > 0) != (b > 0))
        & (np.abs(p - 0.5) > 1e-5)
    )
    a_strength = (1 - p) * np.abs(np.tanh(a))
    b_strength = p * np.abs(np.tanh(b))
    gap = np.where(p > 0.5, a_strength - b_strength, b_strength - a_strength)
    expected = allowed & (gap > 0)
    # Device tanh and weighted products are float32. Allow a rounding difference
    # only at a nonzero near-tie between opposing reports on an enabled method.
    tol = 4 * np.finfo(np.float32).eps * np.maximum(a_strength, b_strength)
    boundary = allowed & (gap != 0) & (np.abs(gap) <= tol)
    if ((gate != expected) & ~boundary).any():
        raise ValueError(f"Inconsistent {prefix} edit gate")


def policy(obs, ep, raw):
    """Verify historical coefficients and traces without reading any new labels."""
    mid = {
        "trainHidden": raw["midHidden"],
        "mean": raw["midMean"],
        "scale": raw["midScale"],
        "coef": raw["midCoef"],
    }
    width = thin._reader(obs, mid)
    if raw["trainHidden"].shape != (64, 4, 2, width):
        raise ValueError("Expected the same width at both depths")

    timed = thin._array(raw, "timedP", (7, 64, 4))
    # The old audit expects hard choices at 0 and 4. Supply them from 1 for
    # that audit, then independently check both replaced measurements below.
    view = raw | {"timedP": timed[[1, 1, 2, 3, 1, 5, 6]]}
    decisions = thin.policy(obs, ep, view)
    p = np.where(ep["choice"] == 1, ep["weight"], 1.0 - ep["weight"])
    thin._close(timed[[0, 4]], p[None, :, None], "soft probabilities")
    _check_gate(raw, "timed", [False, False, False, True, False, False, True])
    _check_gate(raw, "intervention", [True] * 4)
    return decisions


def report():
    obs, ep = data.read(8927), data.read(8928)
    rows = [policy(obs, ep, data.read(n)) for n in (8929, 8930)]
    return {
        "run": 8931,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8927, 8931)],
        "arms": data.ARMS,
        "layout": (
            "Model, method, policy, request. Intervention order is observed, "
            "own flip, other flip and restored. Only positive scores predict yes. "
            "Both readers, bindings, probabilities and conditional edit flags "
            "checked. Opposing evidence within four float32 epsilons relative "
            "to the stronger term allows device rounding except at exact ties."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8931, "policy"), *report())
