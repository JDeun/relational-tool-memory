"""Independent rational replay of the four public FERRY controls.

Calibration pools training locations by their old paired effects. Validation
targets determine only score labels and the retrospective majority strata.
"""

from fractions import Fraction
from itertools import product

_SEEDS = ("992401", "992402")
_WORLDS = 128
_LAWS = ("uniform", "upper", "upperAtInternal", "withdrawn")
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


def _read(row, target):
    _keys(row, ("old", "anchor", "binding", "requests"))
    _keys(target, ("outcomes", "ambiguous"))
    _bits(row["binding"], 2)
    _bits(row["requests"], 6)
    _bits(target["outcomes"], 2)
    _bits([target["ambiguous"]], 1)
    _length(row["old"], 2)
    counts = []
    for k, lane in enumerate(row["old"]):
        _length(lane, 5)
        counts.append(sum(_effect(pair, 5 * k + i) for i, pair in enumerate(lane)))
    return counts, _value(row["anchor"], 99, 0)


def _fit(history, branches, train):
    hits = [1] * 6
    totals = [2] * 6
    mismatches = 1
    for row, probes, target in zip(history, branches, train, strict=True):
        counts, anchor = _read(row, target)
        _length(probes, 2)
        for k, count in enumerate(counts):
            truth = anchor ^ target["outcomes"][k]
            hits[count] += truth
            totals[count] += 1
            mismatches += _effect(probes[k], 10 + k) != truth
    return tuple(Fraction(h, t) for h, t in zip(hits, totals, strict=True)), Fraction(
        mismatches, 2 + 2 * len(train)
    )


def _choose(prior, noise, p):
    gains = []
    for m, weight in zip(prior, (1 - p, p), strict=True):
        z = noise + (1 - 2 * noise) * m
        gains.append((weight * (1 - 2 * noise) * m * (1 - m)) ** 2 / (z * (1 - z)))
    return int(gains[1] > gains[0]), gains[0] == gains[1]


def _probability(prior, noise, evidence, p, action, anchor):
    updated = list(prior)
    m = prior[action]
    likelihood = 1 - noise if evidence[action] else noise
    yes = m * likelihood
    no = (1 - m) * (1 - likelihood)
    updated[action] = yes / (yes + no)
    effect = (1 - p) * updated[0] + p * updated[1]
    return 1 - effect if anchor else effect


def _rows(validation, probes, targets, calibration, noise):
    for row, obs, target in zip(validation, probes, targets, strict=True):
        counts, anchor = _read(row, target)
        _keys(obs, ("0", "1"))
        evidence = tuple(_effect(obs[str(k)], 10 + k) for k in range(2))
        prior = tuple(calibration[count] for count in counts)
        ambiguous = Fraction(1 + sum(row["requests"]), 8)
        role_probs = (Fraction(0), Fraction(1), ambiguous)
        # Complementing both old setting outputs leaves each XOR intact.
        for flip, _, role, _lang in product(range(2), range(2), range(3), range(2)):
            mapping = row["binding"][0] ^ row["binding"][1] ^ flip
            p = 1 - role_probs[role] if mapping else role_probs[role]
            controls = {}
            for arm, w in (("uniform", _HALF), ("upper", p)):
                choice, tied = _choose(prior, noise, w)
                forecasts = tuple(
                    _probability(prior, noise, evidence, w, k, anchor) for k in (0, 1)
                )
                controls[arm] = (choice, tied, forecasts)
            # The hidden role is used only after both action forecasts exist.
            lane = (role if role < 2 else target["ambiguous"]) ^ mapping
            label = target["outcomes"][lane]
            matches = (label ^ anchor) == int(counts[lane] >= 3)
            yield controls, label, matches


def _stream(value):
    if type(value) is not str or len(value) != 24 * _WORLDS or set(value) - {"0", "1"}:
        raise ValueError("Incomplete binary stream")


def _seed(rows, choices, predictions):
    for arm in ("uniform", "upper", "withdrawn", "internal"):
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
            law = "uniform" if arm in ("uniform", "withdrawn") else "upper"
            expected, _, forecasts = controls[law]
            if arm == "upperAtInternal":
                action = int(choices["internal"][i])
            else:
                action = int(choices[arm][i])
                if action != expected:
                    raise ValueError(f"{arm} choice disagrees with exact gain")
            prob = forecasts[action]
            bits = predictions[arm]
            if int(bits["bits"][i]) != int(prob > _HALF) or int(
                bits["defer"][i]
            ) != int(_QUARTER <= prob <= 1 - _QUARTER):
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
    """Reconstruct public laws and score their 24 decisions per validation world."""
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
    calibration, noise = _fit(history["train"], branches, train)
    rows = list(_rows(history["validation"], probes, targets, calibration, noise))
    return {seed: _seed(rows, choices[seed], predictions[seed]) for seed in _SEEDS}
