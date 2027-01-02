"""Dialogue-disjoint fit of the value pointer and the episodic/relational reads."""

from dataclasses import dataclass

import numpy as np
from turn_candidates import features, slate
from turn_data import transition
from turn_neural import intervene, unit


def changes(d, labels):
    last = [frozenset() for _ in d.fields]
    for u, y in enumerate(labels):
        if y is None:
            continue
        for f, values in enumerate(y):
            if transition(last[f], values) in ("add", "replace"):
                yield u, f, values
        last = y


class Bank:
    def __init__(self, training, views, ids):
        bindings = []
        centers = []
        for j in ids:
            d, y = training[j]
            v = views[j]
            centers.append(v.roles)
            for u, f, values in changes(d, y):
                ends = sorted(
                    {c.hi for c in slate(d, u, f) if c.hi and c.value in values}
                )
                for end in ends:
                    bindings.append((v.contexts[u][end - 1], v.roles[f]))
        self.mean = np.vstack(centers).mean(0)
        x, t = map(np.stack, zip(*bindings, strict=True))
        self.center = x.mean(0)
        self.keys = unit(x - self.center)
        self.roles = unit(t - self.mean)
        k = self.keys @ self.keys.T
        self.inverse = np.linalg.inv(k + 0.25 * np.eye(len(k), dtype=k.dtype))

    def scores(self, words, roles):
        """Columns include a literal match, an example and a ridge prediction."""
        q = unit(words - self.center) @ self.keys.T
        align = self.roles @ unit(roles - self.mean).T
        ix = q.argmax(axis=1)
        example = q[np.arange(len(q)), ix, None] * align[ix]
        rel = q @ (self.inverse @ align)
        direct = unit(words) @ unit(roles).T
        return np.stack(
            (
                direct,
                direct - direct.mean(1, keepdims=True),
                example,
                rel,
                rel - rel.mean(1, keepdims=True),
            ),
            axis=-1,
        )


def matrix(d, u, f, cs, scores):
    a = features(d, u, f, cs)
    idx = np.array([[c.lo, c.hi] for c in cs], dtype=int)
    z = scores[:, f]
    z0 = np.vstack((np.zeros((1, z.shape[1]), dtype=z.dtype), z))
    s = np.cumsum(z0, axis=0)
    lo, hi = idx.T
    mean = (s[hi] - s[lo]) / np.maximum(1, hi - lo).astype(z.dtype)[:, None]
    first = z0[np.where(hi, lo + 1, 0)]
    return np.column_stack((a, first, mean, z0[hi]))


def without_memory(x):
    x = x.copy()
    x[:, -15:].reshape(len(x), 3, 5)[:, :, 2:] = 0
    return x


def fit(training, views, examples, banks):
    """Equal weight per representable change, and per positive/negative group."""
    x, y, w = [], [], []
    for j in examples:
        d, labels = training[j]
        v = views[j]
        for u, f, values in changes(d, labels):
            cs = slate(d, u, f)
            good = np.array([c.value in values for c in cs])
            if not good.any() or good.all():
                continue
            scores = banks[j].scores(v.contexts[u], v.roles)
            x.append(matrix(d, u, f, cs, scores))
            y.append(good)
            w.append(np.where(good, 1 / good.sum(), 1 / (~good).sum()))
    a = np.vstack(x).astype(np.float64)
    y = np.concatenate(y)
    w = np.concatenate(w)

    def solve(a):
        avg = np.average(a, weights=w, axis=0)
        sd = np.sqrt(np.average((a - avg) ** 2, weights=w, axis=0) + 1e-4)
        h = (a - avg) / sd
        b = h.T * w
        v = np.linalg.solve(b @ h + 12 * np.eye(h.shape[1]), b @ y) / sd
        return v, 0.5 - avg @ v

    return {"full": solve(a), "bare": solve(without_memory(a))}


@dataclass
class Proposal:
    value: str
    source: str
    score: float
    features: np.ndarray
    key: np.ndarray
    strength: float
    states: dict | None = None


def propose(d, view, bank, models):
    out = {k: [] for k in models}
    for u, z in enumerate(view.contexts):
        scores = bank.scores(z, view.roles)
        for rows in out.values():
            rows.append([])
        for f, role in enumerate(view.roles):
            cs = slate(d, u, f)
            if not cs:
                raise ValueError("No public proposal")
            a = matrix(d, u, f, cs, scores)
            for name, (coef, bias) in models.items():
                x = without_memory(a) if name == "bare" else a
                pred = x @ coef + bias
                i = int(pred.argmax())
                c = cs[i]
                other = max(
                    (
                        s
                        for cand, s in zip(cs, pred, strict=True)
                        if cand.value != c.value
                    ),
                    default=pred[i],
                )
                key = z[c.hi - 1] if c.hi else role
                info = np.r_[
                    x[i],
                    pred[i],
                    pred[i] - other,
                    unit(view.ends[u]) @ unit(role),
                    unit(key) @ unit(view.ends[u]),
                ]
                strength = np.clip(0.5 + x[i, -2], 0, 1)
                out[name][-1].append(
                    Proposal(c.value, c.source, float(pred[i]), info, key, strength)
                )
    return out


def attach(layer, views, runs):
    """Batched over proposals. A stored state's vector survives later KEEP operations."""
    for start in range(0, len(runs), 4):
        rows = [
            (v.ends[u], v.roles[f], p)
            for j in range(start, min(start + 4, len(runs)))
            for v in [views[j]]
            for u, row in enumerate(runs[j]["full"])
            for f, p in enumerate(row)
        ]
        z, r, ps = zip(*rows, strict=True)
        branches = intervene(
            layer,
            np.stack(z),
            np.stack(r),
            np.stack([p.key for p in ps]),
            np.array([p.strength for p in ps], np.float32),
        )
        vectors = {k: unit(x) for k, x in branches.items()}
        for i, p in enumerate(ps):
            p.states = {k: x[i] for k, x in vectors.items()}
        for j in range(start, min(start + 4, len(runs))):
            for row, full in zip(runs[j]["bare"], runs[j]["full"], strict=True):
                for p, q in zip(row, full, strict=True):
                    p.states = {"zero": q.states["zero"]}


def pointers(training, dialogs, views, layer):
    # For held fold i, fit the pointer on i+1 using a bank from the other two.
    all_train = list(range(len(training)))
    runs = [None] * len(dialogs)
    held_banks = {}
    for i in range(4):
        held = all_train[i::4]
        examples = all_train[(i + 1) % 4 :: 4]
        bank = Bank(training, views, sorted(set(all_train) - set(held) - set(examples)))
        models = fit(training, views, examples, dict.fromkeys(examples, bank))
        support = Bank(training, views, sorted(set(all_train) - set(held)))
        for j in held:
            held_banks[j] = support
            runs[j] = propose(dialogs[j], views[j], support, models)
    models = fit(training, views, all_train, held_banks)
    bank = Bank(training, views, all_train)
    for j in range(len(training), len(dialogs)):
        runs[j] = propose(dialogs[j], views[j], bank, models)
    attach(layer, views, runs)
    return runs, len(bank.keys)
