"""ANEMONE. Correcting a purchased ledger and replanning are different tasks.

Only the integer policy collects evidence. Replayed or reversed states always
use the same recorded suffix. Replanning stops at the next command, before
looking at any later receipt. No counterfactual response is imputed.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from struct import Struct
from typing import NamedTuple

HYPOTHESES = tuple((s, a, b, s ^ a, s ^ b) for s, a, b in product((0, 1), repeat=3))
PRIOR = (5, 1, 1, 1, 1, 1, 1, 5)
COMMANDS = range(5)
MODES = ("delete", "flip", "source")
PHASES = ("correct", "undo", "redo")
ZERO = (0,) * 8
FLOAT = Struct("<f")
VECTOR = Struct("<8f")


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def sum32(values):
    total = 0.0
    for x in values:
        total = f32(total + x)
    return total


INITIAL = tuple(f32(x / sum(PRIOR)) for x in PRIOR)


def masses(state):
    if len(state) != 8 or any(e < 0 for e in state):
        raise ValueError("invalid exponent state")
    return tuple(prior * 3**e for prior, e in zip(PRIOR, state, strict=True))


def replay(log):
    # Independent chronology: multiply integer likelihoods alongside counts.
    raw = list(PRIOR)
    counts = list(ZERO)
    for command, answer in log:
        for i, bits in enumerate(HYPOTHESES):
            if bits[command] == answer:
                counts[i] += 1
                raw[i] *= 3
    if tuple(raw) != masses(counts):
        raise ArithmeticError("integer likelihood mismatch")
    return tuple(counts)


def choose(state):
    w = masses(state)
    total = sum(w)
    positive = [
        sum(p * h[c] for h, p in zip(HYPOTHESES, w, strict=True)) for c in COMMANDS
    ]
    # The common squared denominator cancels. Repeats remain eligible.
    return max(COMMANDS, key=lambda c: positive[c] * (total - positive[c]))


def collect(word):
    log = []
    for response in word:
        log.append((choose(replay(log)), response))
    return tuple(log)


def match(h, event):
    return int(event is not None and h[event[0]] == event[1])


def revise(state, old, new):
    # No other record or previously cached prefix enters this update.
    return tuple(
        e - match(h, old) + match(h, new)
        for e, h in zip(state, HYPOTHESES, strict=True)
    )


def step32(state, event, inverse=False):
    values = []
    for p, h in zip(state, HYPOTHESES, strict=True):
        likelihood = 0.75 if match(h, event) else 0.25
        values.append(f32(p / likelihood if inverse else p * likelihood))
    total = sum32(values)
    return tuple(f32(v / total) for v in values)


def replay32(log):
    state = INITIAL
    for event in log:
        state = step32(state, event)
    return state


def revise32(state, old, new):
    if old is not None:
        state = step32(state, old, True)
    if new is not None:
        state = step32(state, new)
    return state


class Readout(NamedTuple):
    probabilities: tuple
    scores: tuple
    margins: tuple
    decisions: tuple


def read(values, fp=False):
    if fp:
        probs = values
    else:
        w = masses(values)
        probs = tuple(Q(v, sum(w)) for v in w)
    accumulate = sum32 if fp else sum
    pairs = [
        tuple(
            accumulate(p for p, h in zip(probs, HYPOTHESES, strict=True) if h[c] == bit)
            for bit in (0, 1)
        )
        for c in COMMANDS
    ]
    return Readout(
        probs,
        tuple(t for f, t in pairs),
        tuple(f32(t - f) if fp else t - f for f, t in pairs),
        tuple(int(t > f) for f, t in pairs),
    )


def bits(values):
    return VECTOR.pack(*values)


def compare(stats, observed, reference):
    # Reference probabilities are rounded once if they are exact rationals.
    stats["cases"] += 1
    stats["state_bits_equal"] += int(
        bits(observed.probabilities) == bits(reference.probabilities)
    )
    for field in ("probabilities", "scores", "margins"):
        key = field + "_max_error"
        paired = zip(getattr(observed, field), getattr(reference, field), strict=True)
        stats[key] = max(stats[key], max(abs(float(a) - float(b)) for a, b in paired))
    mismatch = sum(
        a != b for a, b in zip(observed.decisions, reference.decisions, strict=True)
    )
    stats["decision_mismatches"] += mismatch
    stats["cases_with_decision_mismatch"] += int(mismatch > 0)
    stats["decision_mismatches_threshold_half"] += sum(
        (a > 0.5) != (b > 0.5)
        for a, b in zip(observed.scores, reference.scores, strict=True)
    )


def replacement(event, mode):
    cmd, y = event
    return {"delete": None, "flip": (cmd, 1 - y), "source": ((cmd + 1) % 5, y)}[mode]


def edit(log, i, event):
    return log[:i] + (() if event is None else (event,)) + log[i + 1 :]


def new_summary():
    return {
        "policy": Counter(),
        "by_index": [Counter() for _ in range(5)],
        "phases": {
            phase: {
                kind: Counter()
                for kind in (
                    "exponent_vs_replay",
                    "fp_replay_vs_exact",
                    "fp_edit_vs_exact",
                    "fp_edit_vs_replay",
                    "fp_edit_vs_saved",
                    "exact_vs_original",
                )
            }
            for phase in PHASES
        },
    }


def audit(log, i, mode, summary):
    old = log[i]
    new = replacement(old, mode)
    changed = edit(log, i, new)
    original = replay(log)
    initial_read = read(original)
    state = original
    fp = replay32(log)
    saved = read(fp, True)
    first_edit = None
    if i + 1 < len(log):
        # No suffix after the edited prefix is used to choose the next action.
        original_next = log[i + 1][0]
        prefix = edit(log[: i + 1], i, new)
        recomputed = choose(replay(prefix))
        different = original_next != recomputed
        for row in (summary["policy"], summary["by_index"][i]):
            row["eligible"] += 1
            row["next_command_changed"] += int(different)
        if different and "witness" not in summary:
            summary["witness"] = {
                "old_prefix": log[: i + 1],
                "revised_prefix": prefix,
                "logged_next": original_next,
                "replanned_next": recomputed,
            }
    for phase, remove, add, target in (
        ("correct", old, new, changed),
        ("undo", new, old, log),
        ("redo", old, new, changed),
    ):
        state = revise(state, remove, add)
        fp = revise32(fp, remove, add)
        reference = replay(target)
        truth = read(reference)
        current = read(fp, True)
        fresh = read(replay32(target), True)
        if phase == "correct":
            first_edit = current
        if bytes(state) != bytes(reference) or masses(state) != masses(reference):
            raise ArithmeticError("exponent or mass reconstruction")
        row = summary["phases"][phase]
        compare(row["exponent_vs_replay"], read(state), truth)
        row["exponent_vs_replay"]["exponent_bytes_equal"] += 1
        compare(row["fp_replay_vs_exact"], fresh, truth)
        compare(row["fp_edit_vs_exact"], current, truth)
        compare(row["fp_edit_vs_replay"], current, fresh)
        compare(
            row["fp_edit_vs_saved"], current, first_edit if phase == "redo" else saved
        )
        compare(row["exact_vs_original"], truth, initial_read)


def merge(items):
    merged = Counter()
    for row in items:
        for key, value in row.items():
            merged[key] = (
                max(merged[key], value)
                if key.endswith("_max_error")
                else merged[key] + value
            )
    return merged


def study():
    by_mode = {mode: new_summary() for mode in MODES}
    probability = Q()
    actions = Counter()
    for word in product((0, 1), repeat=5):
        log = collect(word)
        actions.update(cmd for cmd, _ in log)
        probability += Q(sum(masses(replay(log))), sum(PRIOR) * 4 ** len(log))
        for i, mode in product(range(5), MODES):
            audit(log, i, mode, by_mode[mode])
    if probability != 1:
        raise ArithmeticError("adaptive tree mass")
    overall = {
        phase: {
            kind: merge(row["phases"][phase][kind] for row in by_mode.values())
            for kind in by_mode["delete"]["phases"][phase]
        }
        for phase in PHASES
    }
    return {
        "histories": 32,
        "path_mass": str(probability),
        "command_counts": actions,
        "policy": merge(row["policy"] for row in by_mode.values()),
        "overall": overall,
        "by_mode": by_mode,
        "note": "Unweighted enumeration of 32 response words, 480 correlated edits. Only indices 0..3 have a later logged command. Fixed-suffix replay uses the actual commands and receipts. State bits compare eight FP32 probabilities, with exact references rounded once. Exponent comparison additionally checks eight counts byte by byte. Scores are probabilities of 1. Decisions compare the two masses, ties 0. Threshold-half counts compare each side's P(1)>0.5. FP edit vs saved compares to original for correct/undo and to the first correction for redo.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
