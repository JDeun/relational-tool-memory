"""R7071. Rebuild literal features, held-out fits, corrections and paired outcomes."""

from collections import Counter, defaultdict
from os.path import commonprefix

import numpy as np
import rtm_repair_iodelta_check as check
import rtm_repair_iodelta_data as src
from rtm_repair_aliasbind_verify import reference
from rtm_repair_anchorkey_verify import read, vote
from rtm_repair_casetransfer_verify import solve
from rtm_repair_casewrite_verify import margin

io, PINS = src.io, src.PINS
DEST = src.file(7071, "verify")


def literals(prompts):
    """Retain the request's exact visible strings, including code-point notation."""
    if prompts.shape != (64, 2):
        raise ValueError("Missing paired displays")
    pairs = []
    for first, second in prompts:
        rows = first.splitlines()
        if len(rows) != 5 or second.splitlines()[2:] != rows[2:]:
            raise ValueError("Request changes with the display order")
        parts = rows[2].split("`")
        if len(parts) != 5 or not parts[1] or not parts[3]:
            raise ValueError("Expected two visible literals")
        pairs.append((parts[1], parts[3]))
    return pairs


def character(x, y):
    features = np.array(
        [
            len(x),
            len(y),
            sum((Counter(x) & Counter(y)).values()),
            len(commonprefix([x, y])),
            len(commonprefix([x[::-1], y[::-1]])),
            sum(c.isdigit() for c in x),
            sum(c.isdigit() for c in y),
        ],
        dtype=float,
    )
    features /= len(x) + len(y)
    return features / np.linalg.norm(features)


def characters(data):
    """Build centers from the past only. Queries expose group and language."""
    history = defaultdict(list)
    for key, pair in zip(data["historyIndex"], literals(data["history"]), strict=True):
        history[tuple(key[:3])].append(character(*pair))
    if set(history) != set(np.ndindex(8, 2, 2)) or any(
        len(rows) != 2 for rows in history.values()
    ):
        raise ValueError("Expected two supports per function and language")
    centers = {key: np.mean(xs, axis=0) for key, xs in history.items()}

    def scores(index, prompts):
        result = np.zeros(64)
        for i, ((g, lang), pair) in enumerate(
            zip(index[:, :2], literals(prompts), strict=True)
        ):
            a, b = (centers[g, lang, side] for side in (0, 1))
            diff = a - b
            if diff @ diff <= 4e-24:
                continue
            z = character(*pair)
            value = (2 * z - a - b) @ diff / (diff @ diff)
            result[i] = np.clip(value, -1, 1)
        return result

    return scores(data["calibrationIndex"], data["calibration"]), scores(
        data["index"], data["prompt"]
    )


def designs(a, y, scores, h):
    s, o, w = scores.T
    return (
        np.column_stack([y, s, o, w, h]),
        np.column_stack([a, s, o, w, h]),
        np.column_stack([a, s, o, w, h, a * abs(s), s * abs(a)]),
    )


def readers(raw, calibration_index, group, old_h, current_h):
    """Recover all decisions from clean calibration fits excluding each test pair."""
    train = margin(read(raw, "calibrationLogits", (2, 64, 2, 2)))
    old_scores = read(raw, "calibrationScore", (2, 64, 3))
    learn = designs(train[0], train[1], old_scores[1], old_h)
    logits = read(raw, "logits", (8, 64, 2, 2))
    margins = margin(logits)
    scores = read(raw, "score", (8, 64, 3))
    weights = []
    for g in range(8):
        use = calibration_index[:, 0] != g
        if use.sum() != 56:
            raise ValueError("Missing calibration rows")
        target = 1 - 2 * calibration_index[use, 2].astype(int)
        weights.append([solve(x[use], target) for x in learn])
    per_method = [np.stack(col)[group] for col in zip(*weights, strict=True)]
    votes = []
    primary = []
    for stage in range(1, 6):
        reverse = (stage == 2) | ((stage == 4) & (group == 4))
        h = np.where(reverse, -current_h, current_h)
        features = designs(margins[0], margins[stage], scores[stage], h)
        fitted = [
            np.sum(w * x, axis=1) for w, x in zip(per_method, features, strict=True)
        ]
        primary.append(vote(fitted[0]))
        if stage <= 2:
            raw_values = [
                margins[0],
                *scores[stage].T,
                h,
                margins[stage],
                margins[stage + 5],
            ]
            votes.append(vote(np.stack([*fitted, *raw_values])))

    matched = True
    errors = []
    rows = np.arange(64)
    if_good_or_inverted = np.stack(primary[:2])
    for stage in (3, 4, 5):
        inverted = ((stage == 4) & (group == 4)).astype(int)
        errors.append(abs(logits[stage] - logits[1 + inverted, rows]).max())
        matched &= np.array_equal(
            primary[stage - 1], if_good_or_inverted[inverted, rows]
        )
    errors.append(abs(read(raw, "ordinaryError", (6,))).max())
    ordinary = np.array_equal(
        read(raw, "ordinaryFirst", (6,)), read(raw, "ordinaryLast", (6,))
    )
    return (
        np.stack(votes),
        matched and ordinary and max(errors) <= 0.002,
        np.array(errors),
    )


def paired(clean, index, prompts):
    """Both opposing responses to a shared input must be correct without ties."""
    by_input = defaultdict(list)
    for t, (x, _) in enumerate(literals(prompts)):
        by_input[x].append(t)
    if len(by_input) != 32:
        raise ValueError("Expected 32 distinct visible inputs")
    successes = []
    for pair in by_input.values():
        if len(pair) != 2:
            raise ValueError("Missing opposite ticket")
        a, b = sorted(pair, key=lambda t: index[t, 2])
        if (
            index[a, 2] != 0
            or index[b, 2] != 1
            or not np.array_equal(index[a, [0, 1, 3]], index[b, [0, 1, 3]])
        ):
            raise ValueError("Mismatched input pair")
        successes.append((clean[..., a] == 1) & (clean[..., b] == -1))
    return np.mean(successes, axis=0)


def expected(choices, index, prompts):
    """Average over R7041 endpoint probabilities and case inversion separately."""
    if choices.shape != (2, 2, 10, 64) or not np.isin(choices, (-1, 0, 1)).all():
        raise ValueError("Invalid IO reader decisions")
    joint = reference()["joint"]
    target = 1 - 2 * index[:, 2].astype(int)
    rates = np.zeros((5, 5, 5, 2, 10, 64))
    for true, inferred, inverted in np.ndindex(2, 2, 2):
        chosen = choices[:, inverted] * (1 - 2 * inferred)
        correct = chosen == target * (1 - 2 * true)
        hit = np.where(chosen == 0, 0.5, correct)
        for k, numerator in enumerate((0, 1, 3, 5, 10)):
            mass = joint[:, :, true, inferred] * (
                (numerator if inverted else 10 - numerator) / 10
            )
            rates[:, :, k] += mass[:, :, None, None, None] * hit

    def gaps(keep):
        avg = rates[1, 1, 0][..., keep].mean(-1)
        return np.column_stack(
            [
                avg[:, 8] - avg[:, 3],
                avg[:, 8] - avg[:, 9],
                avg[:, 0] - avg[:, 1:8].max(1),
            ]
        )

    return {
        "rate": rates,
        "delta": gaps(np.ones(64, dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
        "paired": paired(choices[:, 0], index, prompts),
    }


def verify(data, captures, policy, score):
    geometry = np.stack([check.physical(data, raw) for raw in captures])
    if geometry.shape != (2, 7) or not np.isfinite(geometry).all():
        raise ValueError("Incomplete or nonfinite physical check")
    old_h, current_h = characters(data)
    rows = [
        readers(raw, data["calibrationIndex"], data["index"][:, 0], old_h, current_h)
        for raw in captures
    ]
    choices, passed, logit_error = [np.stack(col) for col in zip(*rows, strict=True)]
    if not np.array_equal(policy["choice"], choices) or not np.array_equal(
        policy["passed"], passed
    ):
        raise ValueError("Incorrect decisions or correction checks")
    want = expected(choices, data["index"], data["prompt"])
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect rates, paired outcomes or group comparisons")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "geometryError": geometry,
        "logitError": logit_error,
        "restored": passed,
        "checked": np.asarray(want["rate"].size),
        "decisions": np.asarray(choices.size),
        "pairs": np.asarray(32 * want["paired"].size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[7066])
    captures = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7067)
    ]
    policy = io.load(src.file(7069, "policy"), PINS[7069])
    score = io.load(src.file(7070, "score"), PINS[7070])
    return {
        "run": 7071,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7066, 7067, 7068, 7069, 7070)],
        "layout": "Rebuild visible literal scores, held-out fits, votes, rates, group omissions and paired responses. Geometry errors cover axis, calibration and test scores, calibration and test write norms, then calibration and test signed projections. Logit errors cover first restoration, fifth-group inversion, second restoration and ordinary questions. Max error covers score comparisons.",
    }, verify(data, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
