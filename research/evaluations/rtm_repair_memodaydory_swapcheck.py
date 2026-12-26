"""Independent replay of paired source swaps and translation diagnostics."""

import numpy as np


def check(scores, yes, layout, summary):
    """Reconstruct every context from its question IDs and check integer counts."""
    scores, yes, layout = map(np.asarray, (scores, yes, layout))
    if (
        scores.ndim != 4
        or not len(scores)
        or scores.shape[1:] != (8, 4, 2)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
        or yes.shape != (8, 4, 2)
        or yes.dtype != np.bool_
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or sorted(layout.ravel().tolist()) != list(range(32))
    ):
        raise ValueError(
            "Expected finite paired margins, binary targets and 32 unique IDs"
        )

    cells = {}
    for batch, slot in np.ndindex(8, 4):
        context, within = divmod(int(layout[batch, slot]), 4)
        question, language = divmod(within, 2)
        cells[context, question, language] = (batch, slot)

    n = len(scores)
    scalar = ("hits", "translated", "pattern", "full")
    paired = ("both", "one", "wrong", "changed", "complete")
    counts = {name: np.zeros(n, np.int64) for name in scalar}
    counts.update({name: np.zeros((n, 2), np.int64) for name in paired})
    for context in range(8):
        kinds = []
        for question in range(2):
            en = yes[cells[context, question, 0]]
            ko = yes[cells[context, question, 1]]
            if not np.array_equal(en, ko):
                raise ValueError("Translations disagree on the source targets")
            kinds.append(int(en[0] == en[1]))  # 0 conflict, 1 invariant
        if sum(kinds) != 1:
            raise ValueError("Each context requires one conflict and one invariant")

        for arm in range(n):
            english = {}
            full = True
            for language in range(2):
                complete = pattern = True
                for question, kind in enumerate(kinds):
                    batch, slot = cells[context, question, language]
                    predicted = scores[arm, batch, slot] > 0
                    right = 0
                    for source in range(2):
                        answer = bool(predicted[source])
                        right += int(answer == yes[batch, slot, source])
                        if language == 0:
                            english[question, source] = answer
                        else:
                            counts["translated"][arm] += (
                                answer == english[question, source]
                            )
                    changed = bool(predicted[0] != predicted[1])
                    counts["hits"][arm] += right
                    counts[("wrong", "one", "both")[right]][arm, kind] += 1
                    counts["changed"][arm, kind] += changed
                    pattern &= changed == (kind == 0)
                    complete &= right == 2
                counts["pattern"][arm] += pattern
                counts["complete"][arm, language] += complete
                full &= complete
            counts["full"][arm] += full

    for name, expected in counts.items():
        recorded = np.asarray(summary[name])
        if recorded.dtype.kind not in "iu" or not np.array_equal(recorded, expected):
            raise ValueError(f"Incorrect paired diagnostic {name}")

    both, one, wrong = (counts[key] for key in ("both", "one", "wrong"))
    if (
        not (both + one + wrong == 16).all()
        or not np.array_equal((2 * both + one).sum(1), counts["hits"])
        or not np.array_equal(counts["changed"][:, 0], both[:, 0] + wrong[:, 0])
        or not np.array_equal(counts["changed"][:, 1], one[:, 1])
    ):
        raise ArithmeticError("Inconsistent binary swap counts")
    return True
