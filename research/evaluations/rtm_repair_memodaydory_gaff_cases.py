"""GAFF public command fragments and matched-background grading."""

from itertools import product

import torch

CASES = tuple(product(range(2), range(2), range(4)))
# Signed lexical cues. These specify features only, never final answers.
CUES = ((-1, 1), (1, -1), (-1, -1), (1, 1))


def _render(noise, alignment):
    """Share each three-fragment background across the sixteen commands."""
    cues = noise.new_tensor(
        [(((2 * verb - 1),) * 2, CUES[neg], CUES[fix]) for verb, neg, fix in CASES]
    )
    values = noise[:, None].expand(-1, len(CASES), -1, -1, -1).clone()
    values[:, :, :, 1:, 0] += 0.22 * cues
    values[:, :, :, 1:, 1] += 0.12 * alignment[:, None, None, None] * cues
    return values.flatten(0, 1)


def examples(seed):
    """Pass the model seed. The offset is applied once, within this function."""
    rng = torch.Generator(device="cpu").manual_seed(seed + 100000)

    def draw(*shape):
        return torch.randn(*shape, dtype=torch.float64, device="cpu", generator=rng)

    tools = 0.04 * draw(8, 1, 3, 3, 8)
    backgrounds = 0.15 * draw(8, 8, 3, 3, 8)
    alignment = tools.new_tensor([1] * 32 + [-1] * 32)
    return _render((tools + backgrounds).flatten(0, 1), alignment)


def _actuate(value, op):
    """Apply an operator to an actual binary setting."""
    if op == 0:
        return value
    if op == 1:
        return 1 - value
    if op in (2, 3):
        return op - 2
    raise ValueError("Invalid correction")


def observations():
    """One block of training calls, including two probes for each operator."""
    calls = []
    for verb, neg, fix in CASES:
        y = _actuate(_actuate(verb, neg), fix)
        calls.append(
            [
                verb,
                _actuate(0, neg),
                _actuate(1, neg),
                _actuate(0, fix),
                _actuate(1, fix),
                y,
            ]
        )
    return 2 * torch.tensor(calls, dtype=torch.float64, device="cpu") - 1


def _grade_arm(data):
    result = dict.fromkeys(
        (
            "hits",
            "ordinaryHits",
            "forceHits",
            "bothCorrect",
            "perfect",
            "expectedFlip",
            "expectedHold",
            "matchedFlip",
            "matchedHold",
            "falseConstants",
            "correctOverrides",
            "wrongOverrides",
            "inconsistentOverrides",
        ),
        0,
    )
    # Independently score without the generator's cue table or training calls.
    target = [(verb ^ neg ^ fix) if fix < 2 else (fix & 1) for verb, neg, fix in CASES]
    correct = []
    for start in range(0, len(data), 16):
        block = data[start : start + 16]
        hit = [x == y for x, y in zip(block, target, strict=True)]
        correct.append(hit)
        result["hits"] += sum(hit)
        result["perfect"] += int(all(hit))
        for i in range(8):
            pair = hit[i] and hit[i + 8]
            result["bothCorrect"] += int(pair)
            flips = block[i] != block[i + 8]
            if target[i] != target[i + 8]:
                result["ordinaryHits"] += hit[i] + hit[i + 8]
                result["expectedFlip"] += 1
                result["matchedFlip"] += int(flips)
                result["falseConstants"] += int(not flips)
            else:
                result["forceHits"] += hit[i] + hit[i + 8]
                result["expectedHold"] += 1
                result["matchedHold"] += int(not flips)
                result["correctOverrides"] += int(pair)
                result["wrongOverrides"] += int(not flips and not pair)
                result["inconsistentOverrides"] += int(flips)
    return result, correct


def grade(predictions):
    """Bits for each arm in CASES order. Leave out entire paired backgrounds."""
    if not isinstance(predictions, dict) or not isinstance(
        predictions.get("internal"), list
    ):
        raise TypeError("Requires internal predictions")
    n = len(predictions["internal"])
    if not n or n % 16:
        raise ValueError("Expected full backgrounds")
    arms = {}
    correct = {}
    for name, rows in predictions.items():
        if (
            not isinstance(rows, list)
            or len(rows) != n
            or any(type(bit) is not int or bit not in (0, 1) for bit in rows)
        ):
            raise ValueError("Expected matched unsigned bits")
        arms[name], correct[name] = _grade_arm(rows)
    comparisons = {}
    for name, rows in correct.items():
        if name == "internal":
            continue
        fixed = lost = 0
        changes = []
        for a, b in zip(correct["internal"], rows, strict=True):
            changes.append(sum(a) - sum(b))
            for new, old in zip(a, b, strict=True):
                fixed += int(new and not old)
                lost += int(old and not new)
        delta = fixed - lost
        comparisons[name] = {
            "fixed": fixed,
            "lost": lost,
            "delta": delta,
            "worstLeaveOneOut": delta - max(changes),
            "bothCorrectDelta": arms["internal"]["bothCorrect"]
            - arms[name]["bothCorrect"],
            "perfectDelta": arms["internal"]["perfect"] - arms[name]["perfect"],
        }
    return {
        "backgrounds": n // 16,
        "rows": n,
        "pairs": n // 2,
        "ordinaryRows": n // 2,
        "forceRows": n // 2,
        "arms": arms,
        "comparisons": comparisons,
    }
