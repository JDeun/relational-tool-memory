"""R7041. Verify endpoint swaps, conditional purchases and the paired controls."""

from itertools import product

import numpy as np
import rtm_repair_aliasbind_data as src
import rtm_repair_aliasbind_tools as tools
import rtm_repair_plainbind_data as calibration
from rtm_repair_aliasbind_queries import DESCRIPTIONS, EN, KO
from rtm_repair_anchorkey_verify import read, vote
from rtm_repair_dispatch_policy import lexical

io, PINS = src.io, src.PINS
DEST = src.file(7041, "verify")
CHANGE = (0, 1, 6, 10, 20)
DEN = 2 * 20 * 10 * 10 * 50


def tickets(data):
    """Decode target, language and variant from the text before checking the seed."""
    lookup = {
        row: (group, lang, side, variant)
        for lang, bank in enumerate((EN, KO))
        for group, pair in enumerate(bank)
        for side, items in enumerate(pair)
        for variant, row in enumerate(items)
    }
    prompt = data["prompt"]
    if prompt.shape != (64, 2) or len(lookup) != 64:
        raise ValueError("Incomplete paired displays")
    decoded = []
    for displays in prompt:
        lines = displays[0].splitlines()
        if len(lines) != 5:
            raise ValueError("Malformed request")
        text = lines[2].partition(": ")[2]
        key = lookup.pop(text, None)
        if key is None:
            raise ValueError("Unrecognized or repeated request")
        decoded.append(key)
        group, language, _, _ = key
        tail = (
            ["요청: " + text, "어떤 작업을 요청했나요?", "답:"]
            if language
            else ["Request: " + text, "Which operation was requested?", "Answer:"]
        )
        for j, display in enumerate(displays):
            a, b = DESCRIPTIONS[group][:: 1 - 2 * j]
            if display != "\n".join([f"A. {a}", f"B. {b}", *tail]):
                raise ValueError("Changed candidate order or request")
    index = np.array(decoded)
    order = np.random.default_rng(703607).permutation(64)
    if not np.array_equal(data["index"], index) or not np.array_equal(
        np.ravel_multi_index(index.T, (8, 2, 2, 2)), order
    ):
        raise ValueError("Changed ticket labels or order")
    return index


def replay(data):
    """Re-execute both endpoints and check the passive and active inputs."""
    if data["inputs"].shape != (8, 4) or data["outputs"].shape != (8, 2, 2, 4):
        raise ValueError("Incomplete operation traces")
    if np.unique(data["inputs"]).size != 32:
        raise ValueError("Repeated probe input")
    for i, m, e, s in np.ndindex(8, 2, 2, 4):
        x, y = tools.call(i, m, e, s)
        row = data["outputs"][i]
        if (
            x != data["inputs"][i, s]
            or y != row[m, e, s]
            or y != row[0, m ^ e, s]
            or (y == row[m, 1 - e, s]) != (s == 0)
        ):
            raise ValueError("Incorrect active or passive probe")
    observed = data["outputs"][:, :, 0]
    first = observed == data["outputs"][:, 0, 0][:, None]
    second = observed == data["outputs"][:, 0, 1][:, None]
    if not np.array_equal(data["signal"], first.astype(int) - second.astype(int)):
        raise ValueError("Incorrect endpoint identification")


def readers(raw, prompts, coef):
    """Pair opposite displays and independently form all seven mapping decisions."""
    logits = read(raw, "logits", (3, 64, 2, 2))
    lengths = read(raw, "tokens", (64, 2))
    delta = read(raw, "delta", (3, 64, 2))
    if (
        raw["tokens"].dtype.kind not in "iu"
        or (lengths <= 0).any()
        or not np.array_equal(lengths[:, 0], lengths[:, 1])
        or delta[[0, 2]].any()
        or not (delta[1] > 0).all()
    ):
        raise ValueError("Invalid paired token lengths or intervention sites")
    ab = logits[..., 0] - logits[..., 1]
    a, b, restored = ab[..., 0] - ab[..., 1]
    l = lexical(prompts[:, 0])
    w, t = coef
    direct = np.stack([a, -b, l, w * a + t * l, -w * b + t * l])
    normal = np.concatenate([[a, a], direct])
    swapped = np.concatenate([[b, a], -direct])
    choices = vote(np.stack([normal, swapped], axis=1))
    checks = np.array(
        [
            abs(logits[2] - logits[0]).max(),
            abs(read(raw, "ordinaryError", (6,))).max(),
            np.count_nonzero(vote(restored) != vote(a)),
            np.count_nonzero(
                read(raw, "ordinaryFirst", (6,)) != read(raw, "ordinaryLast", (6,))
            ),
        ]
    )
    return choices, checks


def reference():
    """Keep the two recording errors independent conditional on one old mapping."""
    joint = np.zeros((5, 5, 2, 2), dtype=np.int64)
    probes = np.zeros((5, 5), dtype=np.int64)
    for k, changes in enumerate(CHANGE):
        for d, stale, e1, e2, buy in product((0, 1), repeat=5):
            n = (
                (changes if stale else 20 - changes)
                * (1 if e1 else 9)
                * (1 if e2 else 9)
                * (9 if buy else 41)
            )
            first, second = d ^ stale ^ e1, d ^ stale ^ e2
            purchased = (False, first != second, True, bool(buy), False)
            for rule, paid in enumerate(purchased):
                inferred = d if paid else (0 if rule == 4 else first)
                joint[k, rule, d, inferred] += n
                if paid:
                    probes[k, rule] += n
    if not (joint.sum((-1, -2)) == DEN).all() or not np.array_equal(
        joint[:, :4], joint[:, :4, ::-1, ::-1]
    ):
        raise ValueError("Lost mass or asymmetric sign errors")
    misses = joint[:, :, 0, 1] + joint[:, :, 1, 0]
    return {
        "joint": joint / DEN,
        "calls": probes / DEN,
        "risk": (25 * misses + 2 * probes) / (25 * DEN),
    }


def expected(choice, index, joint):
    truth = 1 - 2 * index[:, 2]
    rates = np.zeros((*joint.shape[:2], *choice.shape[:2], 64))
    for d, m in np.ndindex(2, 2):
        selected = choice[:, :, m]
        hit = np.where(selected == 0, 0.5, selected == truth * (1 - 2 * d))
        rates += joint[:, :, d, m, None, None, None] * hit
    # Under simultaneous sign symmetry, switching the hidden representation
    # has the pointwise accuracy of an equal mixture of two static controls.
    difference = rates[:, :4, :, 0] - rates[:, :4, :, 2:4].mean(3)
    if abs(difference).max() > 1e-12:
        raise ValueError("Paired control identity failed")
    leave = []
    for excluded in range(8):
        means = rates[1][..., index[:, 0] != excluded].mean(-1)
        selective = means[1, :, 0]
        leave.append(
            np.column_stack(
                [
                    selective - means[1, :, 1],
                    selective - means[1, :, 2:].max(-1),
                    selective - means[3, :, 0],
                ]
            )
        )
    return rates, np.stack(leave), abs(difference).max(-1)


def verify(data, coef, captures, policy, score):
    index = tickets(data)
    replay(data)
    if not np.array_equal(read(data, "coef", (2, 2)), coef[:, 3, 2:]):
        raise ValueError("Changed selector calibration")
    choices, checks = [
        np.stack(row)
        for row in zip(
            *(
                readers(raw, data["prompt"], w)
                for raw, w in zip(captures, data["coef"], strict=True)
            ),
            strict=True,
        )
    ]
    restored = (checks[:, :2] <= 0.002).all(1) & (checks[:, 2:] == 0).all(1)
    if not np.array_equal(policy["choice"], choices) or not np.array_equal(
        policy["passed"], restored
    ):
        raise ValueError("Incorrect predictions or restoration")
    want = reference()
    want["rate"], want["leave"], identity = expected(choices, index, want["joint"])
    errors = {"identityError": identity}
    for key, value in want.items():
        delta = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = delta.max(-1) if key == "rate" else delta
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect mapping cost, outcome or omission")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "restored": restored,
        "checked": np.asarray(want["rate"].size),
        "decisions": np.asarray(choices.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[7036])
    old = io.load(calibration.DEST, PINS[7030])
    previous = {row.splitlines()[2] for row in old["route"][:, 0]}
    if any(row.splitlines()[2] in previous for row in data["prompt"][:, 0]):
        raise ValueError("Reused calibration question")
    coef = old["coef"]
    captures = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7037)
    ]
    policy = io.load(src.file(7039, "policy"), PINS[7039])
    score = io.load(src.file(7040, "score"), PINS[7040])
    return {
        "run": 7041,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7030, 7036, 7037, 7038, 7039, 7040)],
        "layout": "Recover targets from text, replay endpoint probes and paired model decisions, and count old-map changes and acquisition costs exactly. Check ticket rates, exclusions and the symmetric static-control identity.",
    }, verify(data, coef, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
