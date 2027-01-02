"""Label-free disclosure of binary calls and abstentions, then aggregate grading."""

from math import log

import numpy as np

SEEDS = ("991001", "991002")
ARMS = (
    "chosen",
    "folded",
    "tangent",
    "plain",
    "zero",
    "reverse",
    "edited",
    "withdrawn",
    "restored",
    "orthogonal",
    "irrelevant",
    "single",
    "memory",
    "posterior",
)
_TARGETS = 768
_LIMIT = log(3.0)


def _vector(raw, key, dtype, length):
    if key not in raw:
        raise ValueError("Missing vector " + key)
    x = raw[key]
    if not isinstance(x, np.ndarray) or x.shape != (length,) or x.dtype != dtype:
        raise ValueError("Wrong shape or dtype for " + key)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite vector " + key)
    return x


def _outputs(raw, seed):
    result = {}
    for arm in ARMS:
        x = _vector(raw, seed + "_" + arm, np.float64, 2 * _TARGETS)
        if arm == "posterior" and not ((x == 0) | (x == 1)).all():
            raise ValueError("Expected binary posterior probabilities")
        result[arm] = x
    return result


def _string(mask):
    return "".join("1" if bit else "0" for bit in mask)


def _decisions(outputs):
    predictions = {}
    for arm, values in outputs.items():
        if arm == "posterior":
            bit = values > 0.5
            defer = (values >= 0.25) & (values <= 0.75)
        else:
            # Compare logits directly to keep the inclusive decision boundaries.
            bit = values > 0
            defer = np.abs(values) <= _LIMIT
        predictions[arm] = {"bits": _string(bit), "defer": _string(defer)}
    return predictions


def decide(raw):
    """Read forecasts in stored EN/KO order. Never inspect targets or hidden states."""
    return {seed: _decisions(_outputs(raw, seed)) for seed in SEEDS}


def _brier(arm, values, y):
    if arm == "posterior":
        return float(np.mean((values - y) ** 2))
    # For y=1 use sigmoid(-logit), avoiding loss of tiny residuals from 1-p.
    signed = np.where(y == 1, -values, values)
    with np.errstate(under="ignore"):
        tail = np.exp(-np.abs(signed))
        residual = np.where(signed >= 0, 1.0, tail) / (1.0 + tail)
        return float(np.mean(residual**2))


def _max_error(a, b):
    with np.errstate(over="raise"):
        try:
            return float(np.max(np.abs(a - b)))
        except FloatingPointError as exc:
            raise ArithmeticError("Unrepresentable absolute logit error") from exc


def scores(raw, targets, predictions):
    """Grade sealed decisions and compare restoration without releasing row data."""
    if (
        type(targets) is not list
        or len(targets) != _TARGETS
        or any(type(y) is not int or y not in (0, 1) for y in targets)
    ):
        raise ValueError("Expected 768 binary integer targets")
    if type(predictions) is not dict or set(predictions) != set(SEEDS):
        raise ValueError("Wrong prediction seeds")
    y = np.repeat(np.asarray(targets, dtype=np.float64), 2)
    metrics = {}
    for seed in SEEDS:
        outputs = _outputs(raw, seed)
        if predictions[seed] != _decisions(outputs):
            raise ValueError("Published decisions do not match the sealed outputs")
        first = _vector(raw, seed + "_hashA", np.uint8, 32)
        second = _vector(raw, seed + "_hashB", np.uint8, 32)
        chosen = outputs["chosen"]
        same_scores = chosen.tobytes() == outputs["restored"].tobytes()
        same_state = first.tobytes() == second.tobytes()
        metrics[seed] = {
            "restored": same_scores and same_state,
            "stateRestored": same_state,
            "scoreRestored": same_scores,
            "brier": {k: _brier(k, v, y) for k, v in outputs.items()},
            "foldError": _max_error(chosen, outputs["folded"]),
            "tangentError": _max_error(chosen, outputs["tangent"]),
            "foldBitChanges": int(
                np.count_nonzero((chosen > 0) != (outputs["folded"] > 0))
            ),
            "tangentBitChanges": int(
                np.count_nonzero((chosen > 0) != (outputs["tangent"] > 0))
            ),
        }
    return metrics
