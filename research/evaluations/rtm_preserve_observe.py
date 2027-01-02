"""Infer paired filters from observed matches and choose budgeted checks."""

from math import fsum

from rtm_preserve_world import EXTS

MODES = ("noise", "local", "shared")


def _bit(value):
    return type(value) is int and value in (0, 1)


class Observe:
    def __init__(self, history):
        rows = tuple(tuple(row) for row in history)
        if len(rows) != 8 or any(
            len(row) != 5 or not all(map(_bit, row)) or sum(row[:4]) != 1
            for row in rows
        ):
            raise ValueError("expected eight one-hot match histories with case bits")
        self.labels = tuple(row[:4].index(1) for row in rows)
        if any(self.labels.count(i) != 2 for i in range(len(EXTS))):
            raise ValueError("each extension must match exactly two filters")
        self.belief = tuple(row[-1] for row in rows)
        self.prior = [1, 1, 1]

    def resolve(self, anchor: int, reported: int, check, budget: int):
        if type(budget) is not int or budget not in (1, 2):
            raise ValueError("expected one or two available checks")
        if type(anchor) is not int or not 0 <= anchor < len(self.belief):
            raise ValueError("unknown anchor")
        if not _bit(reported) or reported == self.belief[anchor]:
            raise ValueError("expected a report that the anchor changed")

        label = self.labels[anchor]
        peer = next(
            i for i, value in enumerate(self.labels) if i != anchor and value == label
        )
        filename = "verify." + EXTS[label].upper()
        # Predictions in noise, local and shared order. All other filters stay fixed.
        a, b = self.belief[anchor], self.belief[peer]
        predictions = {anchor: (a, reported, reported), peer: (b, b, b ^ 1)}
        prior = self.prior.copy()
        masses = prior.copy()

        def split(tool):
            # At fixed total mass binary entropy increases with the smaller mass.
            return min(
                fsum(
                    m
                    for m, bit in zip(masses, predictions[tool], strict=True)
                    if bit == v
                )
                for v in (0, 1)
            )

        first = max((anchor, peer), key=split)
        order = (first, peer if first == anchor else anchor)
        calls = []
        for tool in order[:budget]:
            observed = check(tool, filename)
            if not _bit(observed):
                raise ValueError("a check must return a bit")
            calls.append([tool, observed])
            masses = [
                m if bit == observed else 0
                for m, bit in zip(masses, predictions[tool], strict=True)
            ]
            if sum(m > 0 for m in masses) <= 1:
                break
        total = fsum(masses)
        if total == 0:
            raise ValueError("the two observations contradict all three hypotheses")
        posterior = [m / total for m in masses]
        choice = max(range(3), key=posterior.__getitem__)
        updated = list(self.belief)
        for tool in (anchor, peer):
            updated[tool] = predictions[tool][choice]
        self.belief = tuple(updated)
        self.prior = [p + q for p, q in zip(prior, posterior, strict=True)]
        return {
            "peer": peer,
            "prior": prior,
            "calls": calls,
            "posterior": posterior,
            "choice": MODES[choice],
            "belief": updated,
        }
