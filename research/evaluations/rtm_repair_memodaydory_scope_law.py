"""Independent exact replay of public SCOPE probability laws and decision changes.

All comparisons use the internal path's pre-probe decision as their common
reference. A comparator's own pre-probe decision is not inferred from it.
"""

from fractions import Fraction

_SEEDS = ("992301", "992302")
_WORLDS = 144
_LAWS = ("uniform", "upper", "upperAtInternal")
_HALF = Fraction(1, 2)
_QUARTER = Fraction(1, 4)


def _list(value, size):
    if type(value) is not list or len(value) != size:
        raise ValueError(f"Expected a list of length {size}")


def _keys(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"Expected keys {keys}")


def _bit(value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError("Expected a binary integer")
    return value


def _value(row, u, setting):
    _list(row, 3)
    if any(type(v) is not int for v in row) or row[:2] != [u, setting]:
        raise ValueError("Incorrect input or setting")
    return _bit(row[2])


def _effect(pair, u):
    _list(pair, 2)
    return _value(pair[0], u, 0) ^ _value(pair[1], u, 1)


def _world(history, probes, labels):
    _keys(history, ("old", "anchor"))
    _keys(probes, ("0", "1"))
    _list(history["old"], 2)
    _list(labels, 2)
    for y in labels:
        _bit(y)
    anchor = _value(history["anchor"], 99, 0)
    prior = []
    evidence = []
    for lane, archive in enumerate(history["old"]):
        _list(archive, 5)
        count = sum(_effect(pair, 5 * lane + k) for k, pair in enumerate(archive))
        prior.append(Fraction(count + 1, 7))
        evidence.append(_effect(probes[str(lane)], 10 + lane))
    return prior, evidence, anchor, labels


def _gain(m, weight):
    # P(probe=1) = (1+3m)/5. Cancel the factors of 1/25.
    return (weight * 3 * m * (1 - m)) ** 2 / ((1 + 3 * m) * (4 - 3 * m))


def _choice(prior, p):
    a, b = _gain(prior[0], 1 - p), _gain(prior[1], p)
    return int(b > a), a == b


def _posterior(prior, evidence, anchor, p, action):
    updated = list(prior)
    m = prior[action]
    updated[action] = 4 * m / (1 + 3 * m) if evidence[action] else m / (4 - 3 * m)
    effect = (1 - p) * updated[0] + p * updated[1]
    return 1 - effect if anchor else effect


def _decision(prob):
    return (
        "1" if prob > _HALF else "0",
        "1" if _QUARTER <= prob <= 1 - _QUARTER else "0",
    )


def _stream(value):
    if type(value) is not str or len(value) != 12 * _WORLDS or set(value) - set("01"):
        raise ValueError("Incomplete binary stream")


def _counts():
    return {
        "total": 0,
        "correctBefore": 0,
        "correctAfter": 0,
        "wrongToCorrect": 0,
        "correctToWrong": 0,
    }


def _update(cell, before, after):
    cell["total"] += 1
    cell["correctBefore"] += before
    cell["correctAfter"] += after
    cell["wrongToCorrect"] += not before and after
    cell["correctToWrong"] += before and not after


def _seed(worlds, choices, pred):
    if (
        type(choices) is not dict
        or not {"uniform", "upper", "internal"} <= choices.keys()
    ):
        raise ValueError("Missing choices")
    if (
        type(pred) is not dict
        or not {*_LAWS, "before", "internal", "direct"} <= pred.keys()
    ):
        raise ValueError("Missing predictions")
    for actions in choices.values():
        _stream(actions)
    for record in pred.values():
        _keys(record, ("bits", "defer"))
        _stream(record["bits"])
        _stream(record["defer"])

    errors = dict.fromkeys(_LAWS, Fraction(0))
    changes = {
        arm: {
            group: _counts()
            for group in ("all", "matchesOldMajority", "opposesOldMajority")
        }
        for arm in pred
    }
    ties = 0
    for index, (prior, evidence, anchor, labels) in enumerate(worlds):
        uniform, tied = _choice(prior, _HALF)
        ties += 12 * tied
        for offset in range(12):
            row = 12 * index + offset
            lane = (offset // 2) % 2
            upper, _ = _choice(prior, Fraction(lane))
            if (
                int(choices["uniform"][row]) != uniform
                or int(choices["upper"][row]) != upper
            ):
                raise ValueError("Choice disagrees with exact expected gain")
            actions = (uniform, upper, int(choices["internal"][row]))
            label = labels[lane]
            for arm, action in zip(_LAWS, actions, strict=True):
                p = _HALF if arm == "uniform" else Fraction(lane)
                prob = _posterior(prior, evidence, anchor, p, action)
                if _decision(prob) != (pred[arm]["bits"][row], pred[arm]["defer"][row]):
                    raise ValueError(f"{arm} disagrees with exact posterior")
                errors[arm] += (prob - label) ** 2

            # The old majority concerns the effect, not raw success. Undo the
            # current baseline before assigning the group.
            matches = (label ^ anchor) == int(prior[lane] > _HALF)
            group = "matchesOldMajority" if matches else "opposesOldMajority"
            before = int(pred["before"]["bits"][row]) == label
            for arm, record in pred.items():
                after = int(record["bits"][row]) == label
                _update(changes[arm]["all"], before, after)
                _update(changes[arm][group], before, after)
    return {
        "brier": {arm: float(value / (12 * _WORLDS)) for arm, value in errors.items()},
        "uniformGainTies": ties,
        "vsInternalBefore": changes,
    }


def audit(history, observations, choices, pred, targets):
    """Check exact-law calls and return only aggregate validation metrics.

    Ties and transitions count prompt rows. The twelve rows per world
    represent repeated measurements, with one true effect per lane.
    """
    for panel in (history, observations, targets):
        _list(panel, _WORLDS)
    for streams in (choices, pred):
        _keys(streams, _SEEDS)
    worlds = [
        _world(*args) for args in zip(history, observations, targets, strict=True)
    ]
    return {seed: _seed(worlds, choices[seed], pred[seed]) for seed in _SEEDS}
