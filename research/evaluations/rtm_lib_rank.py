"""Scores for unseen library dependencies, given a disclosed version prefix.

Each source project contributes one unit of mass to version statistics and
one to transition statistics (if there is a transition). No score filters the
candidate set. Callers can apply exactly the same mask to all predictors.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class State:
    vocab: tuple[str, ...]
    index: dict[str, int]
    individual: np.ndarray
    projects: np.ndarray
    use: np.ndarray
    support: np.ndarray
    common: np.ndarray
    together: np.ndarray
    coadd: np.ndarray
    after: np.ndarray
    after_add: np.ndarray
    after_drop: np.ndarray
    late: np.ndarray


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 0)


def _cosine(gram):
    norm = np.sqrt(np.diag(gram))
    return _ratio(gram, norm[:, None] * norm[None, :])


class _Counts:
    """Rows denote observed context, columns denote possible first arrivals."""

    def __init__(self, c):
        self.events = np.zeros((c, c))
        self.total = np.zeros(c)
        self.ineligible = np.zeros((c, c))

    def accumulate(self, ids, context, seen, new):
        if not len(context):
            return
        weighted = context.T.astype(np.float64) / len(context)
        idx = np.ix_(ids, ids)
        self.events[idx] += weighted @ new
        self.ineligible[idx] += weighted @ seen
        self.total[ids] += weighted.sum(axis=1)

    def result(self):
        denom = self.total[:, None] - self.ineligible
        # Exposures can cancel to zero if a target is already present.
        return _ratio(self.events, np.maximum(denom, self.events))


def fit(train):
    """Use training projects only. The query project must be left out by the caller."""
    if not train or any(not versions for versions in train.values()):
        raise ValueError("need nonempty training version histories")
    vocab = tuple(sorted({d for vs in train.values() for v in vs for d in v}))
    index = {d: i for i, d in enumerate(vocab)}
    c = len(vocab)
    x = np.zeros((c, 8))
    projects = np.zeros((len(train), c))
    use = np.zeros_like(projects)
    together = np.zeros((c, c))
    coadd = np.zeros_like(together)
    after, plus, minus, late = (_Counts(c) for _ in range(4))
    for row, key in enumerate(sorted(train)):
        versions = train[key]
        n = len(versions)
        ids = np.asarray(sorted({index[d] for v in versions for d in v}), dtype=np.intp)
        if not len(ids):
            continue
        # Compute pairwise products on the small project vocabulary.
        local = {vocab[i]: j for j, i in enumerate(ids)}
        active = np.zeros((n, len(ids)), dtype=bool)
        for t, version in enumerate(versions):
            active[t, [local[d] for d in version]] = True
        seen = np.logical_or.accumulate(active, axis=0)
        new = active[1:] & ~seen[:-1]
        added = active[1:] & ~active[:-1]
        dropped = active[:-1] & ~active[1:]
        freq = active.mean(axis=0)
        projects[row, ids] = 1.0
        use[row, ids] = freq
        mid = (n + 1) // 2
        x[ids] += np.column_stack(
            (
                np.ones(len(ids)),
                active[-1],
                freq,
                new.any(0),
                new[mid - 1 :].any(0),
                active[-1],
                dropped.any(0),
                (added & ~new).any(0),
            )
        )
        a = active.astype(float)
        idx = np.ix_(ids, ids)
        together[idx] += a.T @ a / n
        if n > 1:
            f = new.astype(float)
            coadd[idx] += f.T @ f / (n - 1)
            after.accumulate(ids, active[:-1], seen[:-1], new)
            late.accumulate(
                ids, active[mid - 1 : -1], seen[mid - 1 : -1], new[mid - 1 :]
            )
            plus.accumulate(ids, added[:-1], seen[1:-1], new[1:])
            minus.accumulate(ids, dropped[:-1], seen[1:-1], new[1:])
    x /= len(train)
    x[:, 5] = _ratio(x[:, 5], x[:, 0])
    support = _cosine(projects.T @ projects)
    weighted = _ratio(projects, projects.sum(1, keepdims=True))
    common = _cosine(projects.T @ weighted)
    use = _ratio(use, np.linalg.norm(use, axis=1, keepdims=True))
    return State(
        vocab,
        index,
        x,
        projects,
        use,
        support,
        common,
        _cosine(together),
        _cosine(coadd),
        after.result(),
        plus.result(),
        minus.result(),
        late.result(),
    )


def names(state):
    return state.vocab


def query(state, history):
    """Read past frames only. Leave unknown dependencies out of the vocabulary."""
    c = len(state.vocab)

    def known(frame):
        return np.asarray(
            sorted(state.index[k] for k in frame if k in state.index), dtype=np.intp
        )

    def pool(matrix, ids, maximum=False):
        if not len(ids):
            return np.zeros(c)
        rows = matrix[ids]
        return rows.max(0) if maximum else rows.mean(0)

    frames = [known(v) for v in history[-3:]]
    current = frames[-1] if frames else np.empty(0, dtype=np.intp)
    added = known(history[-1] - history[-2]) if len(history) >= 2 else known(())
    dropped = known(history[-2] - history[-1]) if len(history) >= 2 else known(())
    sim = state.use[:, current].sum(1) ** 2
    neighbors = _ratio(sim @ state.projects, sim.sum())
    r = np.column_stack(
        (
            pool(state.support, current),
            pool(state.support, current, True),
            pool(state.common, current),
            neighbors,
            pool(state.together, current),
            pool(state.together, current, True),
            pool(state.coadd, added),
            pool(state.after, current),
            pool(state.after, current, True),
            pool(state.after_add, added),
            pool(state.after_drop, dropped),
            pool(state.late, current),
        )
    )
    window = np.zeros(c)
    for t, frame in enumerate(frames):
        window += 2**t * pool(state.after, frame)
    if frames:
        window /= 2 ** len(frames) - 1
    x = state.individual.copy()
    direct = {
        "popular": x[:, 0].copy(),
        "introduced": x[:, 3].copy(),
        "neighbors": r[:, 3].copy(),
        "transition": r[:, 7].copy(),
        "common": r[:, 2].copy(),
        "window": window,
    }
    return x, r, direct
