"""Reconstruct R8678 arrival predictions from the recorded SQL replies."""

import numpy as np


def confirm(public, observed, locked, raw, i, pred):
    """Check one backbone, replaying each reader without any further queries."""
    shape = (2, 128, 64, 8)
    if i not in (0, 1):
        raise ValueError("Invalid model index")
    if observed.shape != (7, *shape) or observed.dtype != np.int64:
        raise ValueError("Invalid response panel")
    if pred.shape != (3, 13, *shape) or pred.dtype != np.int64:
        raise ValueError("Invalid prediction panel")

    prompt = public["prompt"]
    original, standard = public["dates"].transpose(4, 0, 1, 2, 3)
    offered, alternate = public["offers"].transpose(4, 0, 1, 2, 3)
    continuity = np.where(public["prior"] == public["current"], 1, -1)
    writer = raw["values"].argmax(axis=-1)

    def signed_flags(arm):
        response = observed[arm]
        day = np.where(response == -1, public["receipt"], response)
        if np.any((day != offered) & (day != alternate)):
            raise ValueError("Receipt outside prior offers")
        sign = np.where(day == offered, 1, -1)
        carrier = sign * continuity[..., 0]
        warehouse = sign * continuity[..., 1]
        code = 2 * (carrier < 0) + (warehouse < 0)
        return carrier, warehouse, code

    def check(arm, seed, expected):
        if not np.array_equal(pred[seed, arm], expected):
            raise AssertionError(f"Mismatch in model {i}, arm {arm}, seed {seed}")

    # Reuse the filter's observations for all direct controls. Reduce the day
    # logits before indexing arrivals so only one seed's predictions are live.
    carrier, warehouse, code = signed_flags(0)
    for arm in range(7):
        index = code if arm == 0 else signed_flags(arm)[2]
        for seed in range(3):
            standard_wins = raw["score"][seed, prompt, index] < 0
            choice = np.where(standard_wins, standard, original)
            check(arm, seed, writer[seed, prompt, choice])

    def compare(arm, preference):
        expected = np.where(preference < 0, standard, original)
        for seed in range(3):
            check(arm, seed, expected)

    for arm, weights in ((7, locked["text"][0]), (8, locked["hidden"][i, 1])):
        a, b = weights.T
        compare(arm, a[prompt] * carrier + b[prompt] * warehouse)
    compare(9, np.where(locked["subject"][prompt] == 0, carrier, warehouse))
    compare(10, carrier)
    off = raw["off"].argmax(axis=-1)[prompt]
    for seed in range(3):
        direct = raw["direct"][seed, prompt, code]
        check(11, seed, np.where(direct < 0, standard, original))
        check(12, seed, off)
