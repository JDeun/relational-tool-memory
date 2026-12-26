"""Run selected strict checks first, then score on separate, directly invoked library operations."""

import numpy as np
import rtm_context_data as data
import rtm_context_policy as policy

OLD = "5ea97982cfd1e2861fbf54995f8ba443d802a3388a29d1b934d3d29e34e26c17"
native = data.native


def cases(native=native, path=data.DEST, digest=OLD):
    # Independent of method, predicted direction, purchase status and displayed position.
    historical = data.io.load(path, digest)
    routed = {
        description: (key, op)
        for key in native.NAMES
        for op, paraphrases in enumerate(native.NOTES[key])
        for description in paraphrases
    }
    notes = historical["notes"][data.NTRAIN :].ravel()
    if len(routed) != 48 or set(notes) != set(routed):
        raise ValueError("Unregistered release")
    messages = dict(
        zip(native.NAMES, historical["messages"][data.NTRAIN :].tolist(), strict=True)
    )
    return [(*routed[s], messages[routed[s][0]]) for s in notes]


def tag(kind, j):
    return kind + chr(97 + j // 26) + chr(97 + j % 26)


def identify(pair, record, marker):
    stage, klass, raw, clean = record
    if (
        stage != 1
        or not klass
        or not raw
        or marker in clean
        or not clean
        or len(set(pair)) != 2
        or clean not in pair
    ):
        raise ValueError("Unknown exception or marker")
    return int(clean == pair[0])


def purchase(versions, mask, native=native):
    if (
        mask.dtype != bool
        or mask.shape[-1] != len(versions)
        or not (mask.sum(-1) == 12).all()
    ):
        raise ValueError("A policy may verify exactly twelve questions")
    flat = mask.reshape(-1, len(versions))
    answers = np.full(flat.shape, 2, dtype=np.int8)
    events = []
    for arm, j in zip(*np.nonzero(flat), strict=True):
        name, version, pair = versions[j]
        marker = tag("cedar", int(j))
        rec = native.run(name, marker, reverse=bool(version), strict=True)
        answers[arm, j] = identify(pair, rec, marker)
        events.append((arm, j, name, marker, *rec))
    return answers.reshape(mask.shape), np.array(events, dtype=str)


def targets(versions, native=native):
    truth = []
    events = []
    for j, (name, version, pair) in enumerate(versions):
        marker = tag("mapletree", j)
        action = native.operations(name, marker)[version]
        try:
            action()
        except native.ERRORS as error:
            raw = str(error)
            rec = (1, type(error).__name__, raw, native.redact(name, raw))
        else:
            raise ValueError("Did not observe a target exception")
        truth.append(identify(pair, rec, marker))
        events.append((j, name, marker, *rec))
    y = np.array(truth, dtype=np.int8)
    np.testing.assert_array_equal(y.reshape(12, 4), np.tile([1, 1, 0, 0], (12, 1)))
    return y, np.array(events, dtype=str)


def score(prob, mask, answers, truth):
    def flat(x):
        return x.reshape(-1, 48)

    expected = policy.cost(flat(prob), truth, flat(mask), flat(answers)).reshape(
        prob.shape
    )
    updated = np.where(mask, answers, prob)
    actual = (updated - truth) ** 2 + 0.04 * mask
    np.testing.assert_array_equal(actual, expected)
    return actual, updated


def shared_lower_bound(versions):
    # If two versions and the two paraphrases are identified in advance,
    # a single observation in each group identifies the complementary branch.
    ask = np.arange(48) % 4 == 0
    answers, events = purchase(versions, ask[None, :])
    first = answers[0, ::4]
    preds = np.stack([first, first, 1 - first, 1 - first], axis=-1).reshape(48)
    return preds, events


def execute(plans, neutral):
    values = {
        k: np.stack([p[k] for p in plans])
        for k in ("prob", "pay", "badProb", "badPay", "fixedProb", "fixedPay")
    }
    np.testing.assert_array_equal(values["prob"], values["fixedProb"])
    np.testing.assert_array_equal(values["pay"], values["fixedPay"])
    p = values["prob"]
    raw = {"prob": np.stack([p, values["badProb"], p])}
    common = values["pay"][:, :, neutral : neutral + 1]
    np.testing.assert_array_equal(common, np.broadcast_to(common[0, 0], common.shape))
    raw["mask"] = np.stack(
        [values["pay"], values["badPay"], np.broadcast_to(common, p.shape)]
    )
    versions = cases()
    raw["reply"], raw["checks"] = purchase(versions, raw["mask"])
    raw["shared"], raw["sharedChecks"] = shared_lower_bound(versions)
    y, raw["targets"] = targets(versions)
    raw["truth"] = y
    raw["cost"], raw["updated"] = score(raw["prob"], raw["mask"], raw["reply"], y)
    raw["sharedCost"] = (raw["shared"] - y) ** 2 + 0.04 * (np.arange(48) % 4 == 0)
    np.testing.assert_array_equal(y, raw["shared"])
    return raw
