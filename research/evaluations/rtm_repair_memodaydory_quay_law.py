"""Independent rational replay of the five public QUAY controls.

Only training data calibrate link reliability, paired effects and probe noise.
The semantic control knows the request type, but neither the true orientation
nor the realized role of an ambiguous request. Validation targets label the
forecasts and determine retrospective strata only.
"""

from fractions import Fraction
from itertools import product

_SEEDS = ("992501", "992502")
_WORLDS = 128
_NEUTRAL = ("uniform", "withdrawn", "erased")
_LAWS = (*_NEUTRAL, "upper", "upperAtInternal")
_ROWS_PER_WORLD = 56
_EPS = Fraction(1, 10**14)
_HALF = Fraction(1, 2)
_QUARTER = Fraction(1, 4)


def _length(value, size):
    if type(value) is not list or len(value) != size:
        raise ValueError(f"Expected a list of length {size}")


def _keys(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError(f"Expected keys {keys}")


def _bits(values, n):
    _length(values, n)
    if any(type(y) is not int or y not in (0, 1) for y in values):
        raise ValueError("Expected plain bits")


def _value(record, u, s):
    _length(record, 3)
    if (
        any(type(v) is not int for v in record)
        or record[:2] != [u, s]
        or record[2] not in (0, 1)
    ):
        raise ValueError("Unexpected tool observation")
    return record[2]


def _effect(pair, u):
    _length(pair, 2)
    return _value(pair[0], u, 0) ^ _value(pair[1], u, 1)


def _target(target):
    _keys(target, ("outcomes", "ambiguous", "orientation"))
    _bits(target["outcomes"], 2)
    _bits([target["ambiguous"], target["orientation"]], 2)


def _read(row):
    _keys(row, ("old", "anchor", "links", "requests"))
    _bits(row["requests"], 6)
    _length(row["links"], 3)
    for pair in row["links"]:
        _bits(pair, 2)
    ones = sum(role ^ lane for role, lane in row["links"])
    majority = int(ones >= 2)
    unanimous = int(ones in (0, 3))
    _length(row["old"], 2)
    counts = []
    for k, lane in enumerate(row["old"]):
        _length(lane, 5)
        counts.append(sum(_effect(pair, 5 * k + i) for i, pair in enumerate(lane)))
    return counts, _value(row["anchor"], 99, 0), majority, unanimous


def _fit(history, branches, train):
    hits = [1] * 6
    totals = [2] * 6
    mismatches = 1
    # The three votes jointly provide one calibration example per world.
    correct = [1, 1]
    worlds = [2, 2]
    for row, probes, target in zip(history, branches, train, strict=True):
        _target(target)
        counts, anchor, majority, unanimous = _read(row)
        correct[unanimous] += majority == target["orientation"]
        worlds[unanimous] += 1
        _length(probes, 2)
        for k, count in enumerate(counts):
            truth = anchor ^ target["outcomes"][k]
            hits[count] += truth
            totals[count] += 1
            mismatches += _effect(probes[k], 10 + k) != truth
    return (
        tuple(Fraction(h, t) for h, t in zip(hits, totals, strict=True)),
        Fraction(mismatches, 2 + 2 * len(train)),
        tuple(Fraction(c, n) for c, n in zip(correct, worlds, strict=True)),
    )


def _choose(prior, noise, p):
    gains = []
    for m, weight in zip(prior, (1 - p, p), strict=True):
        z = noise + (1 - 2 * noise) * m
        gains.append((weight * (1 - 2 * noise) * m * (1 - m)) ** 2 / (z * (1 - z)))
    return int(gains[1] - gains[0] > _EPS), gains[0] == gains[1]


def _probability(prior, noise, evidence, p, action, anchor):
    updated = list(prior)
    m = prior[action]
    likelihood = 1 - noise if evidence[action] else noise
    yes = m * likelihood
    no = (1 - m) * (1 - likelihood)
    updated[action] = yes / (yes + no)
    effect = (1 - p) * updated[0] + p * updated[1]
    return 1 - effect if anchor else effect


def _control(prior, noise, evidence, p, anchor):
    k, tied = _choose(prior, noise, p)
    forecasts = tuple(
        _probability(prior, noise, evidence, p, j, anchor) if j in evidence else None
        for j in range(2)
    )
    return k, tied, forecasts


def _rows(validation, probes, targets, calibration, noise, confidence):
    for row, obs, target in zip(validation, probes, targets, strict=True):
        counts, anchor, majority, unanimous = _read(row)
        if type(obs) is not dict or not obs or not set(obs) <= {"0", "1"}:
            raise ValueError("Expected at least one observed location")
        evidence = {int(k): _effect(pair, 10 + int(k)) for k, pair in obs.items()}
        prior = tuple(calibration[count] for count in counts)
        ambiguous = Fraction(1 + sum(row["requests"]), 8)
        neutral = _control(prior, noise, evidence, _HALF, anchor)
        c = confidence[unanimous]
        semantic = {}
        for flip, role in product(range(2), (Fraction(0), Fraction(1), ambiguous)):
            theta = c if majority ^ flip else 1 - c
            p = theta * (1 - role) + (1 - theta) * role
            semantic[flip, role] = _control(prior, noise, evidence, p, anchor)
        # Neither the irrelevant old-output inversion nor a translation
        # changes the actual role or the information available to these laws.
        _target(target)
        for flip, _, kind, _lang in product(range(2), range(2), range(7), range(2)):
            role = ambiguous if kind == 6 else kind % 2
            controls = {"uniform": neutral, "upper": semantic[flip, role]}
            true_role = target["ambiguous"] if kind == 6 else kind % 2
            lane = true_role ^ target["orientation"] ^ flip
            label = target["outcomes"][lane]
            matches = (label ^ anchor) == int(counts[lane] >= 3)
            yield controls, label, matches


def _decision(prob):
    # Match the worker's threshold snapping without rounding the Brier input.
    for cut in (_QUARTER, _HALF, 1 - _QUARTER):
        if abs(prob - cut) < _EPS:
            prob = cut
            break
    return int(prob > _HALF), int(_QUARTER <= prob <= 1 - _QUARTER)


def _stream(value):
    if (
        type(value) is not str
        or len(value) != _ROWS_PER_WORLD * _WORLDS
        or set(value) - {"0", "1"}
    ):
        raise ValueError("Incomplete binary stream")


def _seed(rows, choices, predictions):
    for arm in (*_NEUTRAL, "upper", "internal"):
        _stream(choices.get(arm))
    for arm in (*_LAWS, "before", "internal"):
        record = predictions.get(arm)
        _keys(record, ("bits", "defer"))
        _stream(record["bits"])
        _stream(record["defer"])
    errors = dict.fromkeys(_LAWS, Fraction(0))
    flips = {
        group: {
            "total": 0,
            "correctBefore": 0,
            "correctAfter": 0,
            "wrongToCorrect": 0,
            "correctToWrong": 0,
        }
        for group in ("matchesOldMajority", "opposesOldMajority")
    }
    ties = {"uniform": 0, "upper": 0}
    for i, (controls, label, matches) in enumerate(rows):
        for name in ties:
            ties[name] += controls[name][1]
        for arm in _LAWS:
            law = "uniform" if arm in _NEUTRAL else "upper"
            expected, _, forecasts = controls[law]
            if arm == "upperAtInternal":
                action = int(choices["internal"][i])
            else:
                action = int(choices[arm][i])
                if action != expected:
                    raise ValueError(f"{arm} choice disagrees with exact gain")
            prob = forecasts[action]
            if prob is None:
                raise ValueError("Missing selected probe")
            bits = predictions[arm]
            if (int(bits["bits"][i]), int(bits["defer"][i])) != _decision(prob):
                raise ValueError(f"{arm} disagrees with exact posterior")
            errors[arm] += (prob - label) ** 2
        before = int(predictions["before"]["bits"][i]) == label
        after = int(predictions["internal"]["bits"][i]) == label
        cell = flips["matchesOldMajority" if matches else "opposesOldMajority"]
        cell["total"] += 1
        cell["correctBefore"] += before
        cell["correctAfter"] += after
        cell["wrongToCorrect"] += not before and after
        cell["correctToWrong"] += before and not after
    return {
        "brier": {arm: float(loss / len(rows)) for arm, loss in errors.items()},
        "gainTies": ties,
        "internalVsBefore": flips,
    }


def audit(history, branches, train, probes, targets, choices, predictions):
    """Reconstruct public laws and score their 56 decisions per validation world."""
    _keys(history, ("train", "validation"))
    for panel in (
        history["train"],
        history["validation"],
        branches,
        train,
        probes,
        targets,
    ):
        _length(panel, _WORLDS)
    for obj in (choices, predictions):
        _keys(obj, _SEEDS)
    calibration, noise, confidence = _fit(history["train"], branches, train)
    rows = list(
        _rows(history["validation"], probes, targets, calibration, noise, confidence)
    )
    return {seed: _seed(rows, choices[seed], predictions[seed]) for seed in _SEEDS}
