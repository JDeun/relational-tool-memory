"""COVE conditional risk under the registered generator, with choices frozen.

The only empirical inputs are past histories, actions and pre-call probability
records. No realized probe result, validation label, hidden state, training
target or fitted weight is consulted. All arms are evaluated on the original
conditional law, including arms whose own view of the past was altered.
"""

from fractions import Fraction as F
from itertools import product

import numpy as np

if __package__:
    from .rtm_repair_memodaydory_cove_exact import exact
    from .rtm_repair_memodaydory_cove_grade import ARMS, SEEDS
else:
    from rtm_repair_memodaydory_cove_exact import exact
    from rtm_repair_memodaydory_cove_grade import ARMS, SEEDS

_WORLDS = 128
_FORMS = ("alias", "explicit", "correction")
_FRESH = (0.2, 0.2, 0.1, 0.1)
_HISTORY_C = (0.1, 0.3, 0.5, 0.8)
_EPS = 1e-12


def _means(history):
    """Bayes probabilities for four fair bits from three noisy pairs each."""
    if type(history) is not list or len(history) != _WORLDS:
        raise ValueError("Expected validation histories only")
    votes = np.empty((_WORLDS, 4), dtype=np.int64)
    signal = np.empty(_WORLDS, dtype=np.int64)
    for i, row in enumerate(history):
        if (
            type(row) is not list
            or len(row) != 6
            or type(row[4]) is not int
            or row[4] not in range(4)
        ):
            raise ValueError("Invalid history or signal")
        signal[i] = row[4]
        for k, pairs in enumerate(row[:4]):
            if type(pairs) is not list or len(pairs) != 3:
                raise ValueError("Expected three historical pairs")
            count = 0
            for pair in pairs:
                if (
                    type(pair) is not list
                    or len(pair) != 2
                    or any(type(x) is not int or x not in (0, 1) for x in pair)
                ):
                    raise ValueError("Expected paired binary outcomes")
                count += pair[0] ^ pair[1]
            votes[i, k] = count
    # The independent nuisance field contributes no likelihood ratio.
    rate = np.empty_like(votes, dtype=float)
    rate[:, :3] = (0.3, 0.3, 0.2)
    rate[:, 3] = np.asarray(_HISTORY_C)[signal]
    odds = ((1 - rate) / rate) ** (2 * votes - 3)
    return odds / (1 + odds), signal


def _panel(history):
    means, signals = _means(history)
    world, rem = divmod(np.arange(len(means) * 48), 48)
    flip, j = divmod(rem, 12)
    m = means[world].copy()
    m[:, 2] = np.where(flip // 2, 1 - m[:, 2], m[:, 2])
    m[:, 3] = np.where(flip % 2, 1 - m[:, 3], m[:, 3])
    form = j % 6 // 2
    # These two conditional probabilities are for the reference law only.
    # They are never supplied to the predictor or used to change its action.
    role0 = j % 2
    conditional = np.column_stack((role0, role0 ^ (form != 1))).astype(float)
    return m, conditional, form, signals[world]


def _marginals(means, conditional):
    a, b, w, c = means.T
    r0, r1 = conditional.T
    role = (1 - c) * r0 + c * r1
    lane = (1 - w) * role + w * (1 - role)
    target = a * (1 - lane) + b * lane
    return role, lane, target


def _grid(means, conditional):
    """Explicitly update one latent probability for each candidate bit value.

    Rows correspond to E0, E1, W, C and no call. Columns match cove_exact:
    observation mass, both conditional target means, Bayes accuracy and loss.
    """
    n = len(means)
    grid = np.empty((n, 5, 5), dtype=np.float64)
    role, lane, prior = _marginals(means, conditional)
    for k, error in enumerate(_FRESH):
        original = means[:, k]
        z = error * (1 - original) + (1 - error) * original
        grid[:, k, 0] = z
        for outcome, likelihood, mass in ((0, error, 1 - z), (1, 1 - error, z)):
            updated = means.copy()
            updated[:, k] = original * likelihood / mass
            grid[:, k, 1 + outcome] = _marginals(updated, conditional)[2]
    grid[:, 4, 0] = 0
    grid[:, 4, 1:3] = prior[:, None]
    weights = np.stack((1 - grid[:, :, 0], grid[:, :, 0]), axis=2)
    q = grid[:, :, 1:3]
    grid[:, :, 3] = (weights * np.maximum(q, 1 - q)).sum(axis=2)
    grid[:, :, 4] = (weights * q * (1 - q)).sum(axis=2)
    if not np.allclose((weights * q).sum(2), prior[:, None], atol=_EPS, rtol=0):
        raise ArithmeticError("Averaging conditional means must recover the prior")
    return grid, role, lane


def _nonnegative(x):
    if not np.isfinite(x).all() or x.min() < -_EPS:
        raise ArithmeticError("Inconsistent risk decomposition")
    return np.maximum(x, 0.0)


def _risk(grid, role, lane, choices, record):
    n = len(grid)
    if type(choices) is not str or len(choices) != n or set(choices) - set("01234"):
        raise ValueError("Expected the sealed single-action stream")
    action = np.frombuffer(choices.encode("ascii"), dtype=np.uint8) - ord("0")
    record = np.asarray(record, dtype=np.float64)
    if (
        record.shape != (n, 5)
        or not np.isfinite(record).all()
        or record.min() < -_EPS
        or record.max() > 1 + _EPS
    ):
        raise ValueError("Invalid pre-call probability table")
    rhat, lhat, prior = record[:, :3].T
    forecast = record[:, 3:]
    skip = action == 4
    if not np.allclose(forecast[skip], prior[skip, None], atol=_EPS, rtol=0):
        raise ValueError("No-call branches must retain the prior")
    # A frozen action selects two hypothetical branches. Their weights come
    # from the reference law, not from the predictor's own fitted parameters.
    selected = grid[np.arange(n), action]
    mass = np.column_stack((1 - selected[:, 0], selected[:, 0]))
    q = selected[:, 1:3]
    before = prior > 0.5 + _EPS
    after = forecast > 0.5 + _EPS
    hit = np.where(after, q, 1 - q)
    accuracy = (mass * hit).sum(1)
    loss = (mass * (q * (1 - forecast) ** 2 + (1 - q) * forecast**2)).sum(1)
    mu = grid[:, 4, 1]
    prior_accuracy = np.where(before, mu, 1 - mu)
    prior_brier = mu * (1 - prior) ** 2 + (1 - mu) * prior**2
    # The optimum for accuracy can differ from the optimum for Brier.
    best_accuracy = grid[:, :, 3].max(1)
    best_brier = grid[:, :, 4].min(1)
    chosen_accuracy = selected[:, 3]
    chosen_brier = selected[:, 4]
    ac = _nonnegative(best_accuracy - chosen_accuracy)
    ai = _nonnegative(chosen_accuracy - accuracy)
    bc = _nonnegative(chosen_brier - best_brier)
    bi = _nonnegative(loss - chosen_brier)
    changed = before[:, None] != after
    fixed = (mass * changed * hit).sum(1)
    lost = (mass * changed * (1 - hit)).sum(1)
    for x, y in (
        (accuracy + ac + ai, best_accuracy),
        (best_brier + bc + bi, loss),
        (bi, (mass * (q - forecast) ** 2).sum(1)),
        (prior_accuracy + fixed - lost, accuracy),
    ):
        if not np.allclose(x, y, atol=_EPS, rtol=0):
            raise ArithmeticError("Conditional risk identity failed")
    return {
        "accuracy": accuracy,
        "brier": loss,
        "priorAccuracy": prior_accuracy,
        "priorBrier": prior_brier,
        "bestAccuracy": best_accuracy,
        "bestBrier": best_brier,
        "selectedAccuracy": chosen_accuracy,
        "selectedBrier": chosen_brier,
        "accuracyChoiceLoss": ac,
        "accuracyInferenceLoss": ai,
        "brierChoiceLoss": bc,
        "brierInferenceLoss": bi,
        "roleBrierExcess": (rhat - role) ** 2,
        "laneBrierExcess": (lhat - lane) ** 2,
        "roleAccuracy": np.where(rhat > 0.5 + _EPS, role, 1 - role),
        "laneAccuracy": np.where(lhat > 0.5 + _EPS, lane, 1 - lane),
        "wrongToCorrect": fixed,
        "correctToWrong": lost,
        "callRate": ~skip,
        "deferRate": (
            mass * ((forecast >= 0.25 - _EPS) & (forecast <= 0.75 + _EPS))
        ).sum(1),
    }


def _summary(metrics, mask):
    count = int(mask.sum())
    if not count:
        return {"rows": 0}
    return {"rows": count, **{k: float(x[mask].mean()) for k, x in metrics.items()}}


def audit(history, choices, raw):
    """Aggregate conditional expectations without accessing any realized outcome."""
    means, conditional, form, signal = _panel(history)
    grid, role, lane = _grid(means, conditional)
    if type(choices) is not dict or set(choices) != set(SEEDS):
        raise ValueError("Unexpected seed set")
    result = {}
    for seed in SEEDS:
        if type(choices[seed]) is not dict or set(choices[seed]) != set(ARMS):
            raise ValueError("Unexpected action arms")
        result[seed] = {}
        for arm in ARMS:
            # No other fields of the private policy bundle are needed.
            metrics = _risk(
                grid, role, lane, choices[seed][arm], raw[seed + "_chosen_" + arm]
            )
            result[seed][arm] = {
                "all": _summary(metrics, np.ones(len(means), dtype=bool)),
                "byForm": {
                    name: _summary(metrics, form == i) for i, name in enumerate(_FORMS)
                },
                "bySignal": {str(i): _summary(metrics, signal == i) for i in range(4)},
            }
    return result


def verify():
    """Check both posterior branches and both optimal risks on the rational grids."""
    cases = [
        case
        for values in ((F(0), F(1, 2), F(1)), (F(1, 4), F(3, 4)))
        for case in product(values, repeat=6)
    ]
    inputs = np.asarray(cases, dtype=np.float64)
    grid, role, lane = _grid(inputs[:, :4], inputs[:, 4:])
    reference = np.asarray(
        [exact(case[:4], case[4:]) for case in cases], dtype=np.float64
    )
    if not np.allclose(grid, reference, atol=_EPS, rtol=0):
        raise ArithmeticError("Bayes update differs from exact joint enumeration")
    for k in range(5):
        record = np.column_stack((role, lane, reference[:, 4, 1], reference[:, k, 1:3]))
        metrics = _risk(grid, role, lane, str(k) * len(cases), record)
        for key, index in (("accuracy", 3), ("brier", 4)):
            if not np.allclose(metrics[key], reference[:, k, index], atol=_EPS, rtol=0):
                raise ArithmeticError("Selected branch differs from exact reference")
    return len(cases)


if __name__ == "__main__":
    print(verify())
