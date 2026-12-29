"""Refit on frequency classes and keep the source event IDs."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_firbanklark as v
import rtm_repair_memodaydory_pebblewoodrail as b
from rtm_repair_memodaydory_firbanklark import a, d

SEEDS = range(204501001, 204501005)


def incident(seed, k):
    R, F, bad, clean, ids = v.incident(seed, k)
    code = (seed - 1 + 2 * k) % 4
    if code != 2:
        bad = clean.copy()
        count = (1, 64, 0, 0)[code]
        if code == 3:
            bad[::3] = (bad[::3] + 1) % R.shape[-1]
        else:
            ix = v.u.stream(seed, 19).choice(bad.size, count, replace=False)
            bad.ravel()[ix] = (bad.ravel()[ix] + 1) % R.shape[-1]
        ids = np.flatnonzero((bad != clean).ravel())
    return R, F, bad, clean, ids


def classes(R):
    n, K = R.size // R.shape[-1], R.shape[-1]
    x = R.reshape(n, K)
    order = np.argsort(-x, axis=1, kind="stable")
    sorted_x = np.take_along_axis(x, order, axis=1)
    marks = np.ones_like(x, bool)
    marks[:, 3:] = sorted_x[:, 3:] != sorted_x[:, 2:-1]
    idx = marks.cumsum(1) - 1
    D = int(idx.max() + 1)
    codes = np.empty_like(x, dtype=np.uint8)
    assert D <= 10
    np.put_along_axis(codes, order, idx, axis=1)
    mass = np.bincount(
        (idx + D * np.arange(n)[:, None]).ravel(), minlength=n * D
    ).reshape(n, D)
    X = np.zeros((n, D, 4))
    np.put_along_axis(X[:, :, 0], codes, x, axis=1)
    X[:, :, 1] = 1.0 / K
    X[:, 0, 2] = 1.0
    X[:, 1, 3] = 1.0
    return codes, mass, X


def normalized(X, mass, beta):
    raw = X[:, :, 0] + np.einsum("nki,ni->nk", X, beta)
    p = raw.clip(1.0e-10)
    return p / (p * mass).sum(1, keepdims=True)


def expand(R, classes_, params):
    codes, mass, X = classes_
    coef = np.broadcast_to(params, (len(X), 4))
    val = normalized(X, mass, coef)
    return np.take_along_axis(val, codes, axis=1).reshape(R.shape)


class Compact:
    def __init__(self, R, F, events):
        self.R, self.F = R, F
        self.events = events.ravel().copy()
        self.epoch = np.zeros_like(self.events)
        self.width = R.shape[-1]
        self.codes, self.mass, self.X = classes(R)
        rows = np.arange(len(events))[:, None]
        self.count = np.zeros_like(self.mass)
        np.add.at(self.count, (rows, self.codes[rows, events]), 1)
        self.selector = np.vstack(
            [F.reshape(-1, 6).T, ~F.reshape(-1, 6).T, np.ones(len(events), bool)]
        )
        self.grams = self.selector @ (
            (self.X.transpose(0, 2, 1) * self.mass[:, None, :]) @ self.X
        ).reshape(-1, 16)
        self.response = np.empty((len(events), 4))
        self.refresh(np.arange(len(events)))

    def refresh(self, idx):
        X = self.X[idx]
        self.response[idx] = np.einsum(
            "nki,nk->ni", X, self.count[idx] / 256.0 - self.mass[idx] * X[:, :, 0]
        )

    def revise(self, ids, revisions, before, after):
        if (
            ids.ndim != 1
            or not len(ids)
            or any(
                arr.shape != ids.shape or arr.dtype.kind != "i"
                for arr in (ids, revisions, before, after)
            )
            or np.any(ids < 0)
            or np.any(ids >= len(self.events))
            or np.unique(ids).size != len(ids)
            or np.any(after < 0)
            or np.any(after >= self.width)
        ):
            raise ValueError("invalid")
        if not np.array_equal(self.epoch[ids], revisions) or not np.array_equal(
            self.events[ids], before
        ):
            raise ValueError("conflict")
        rows = ids // 256
        np.add.at(self.count, (rows, self.codes[rows, before]), -1)
        np.add.at(self.count, (rows, self.codes[rows, after]), 1)
        self.events[ids] = after
        self.epoch[ids] += 1
        self.refresh(np.unique(rows))

    def fit(self):
        coef = np.linalg.solve(
            self.grams.reshape(-1, 4, 4) + np.eye(4),
            (self.selector @ self.response)[..., None],
        )[..., 0]
        fits = [(coef[j + 6], coef[j], coef[-1]) for j in range(6)]
        f = self.F.reshape(-1, 6).T
        active = np.where(f[:, :, None], coef[:6, None, :], coef[6:12, None, :])
        p = (self.X[None, :, :, 0] + np.einsum("nki,jni->jnk", self.X, active)).clip(
            1.0e-10
        )
        p /= np.sum(p * self.mass, axis=2, keepdims=True)
        loss = np.sum(p * (self.mass * p - self.count / 128.0), axis=(1, 2))
        self.fallback = int(np.sum(loss <= loss.min() + 1.0e-9) > 1)
        if self.fallback:
            return self.refit()
        j = int(np.argmin(loss))
        return j, fits[j]

    def refit(self):
        y = np.array(
            [
                np.bincount(row, minlength=self.width)
                for row in self.events.reshape(-1, 256)
            ]
        )
        fits, ids = v.b.w.c.candidates(self.R, self.F, y.reshape(self.R.shape) / 256.0)
        return int(ids[0]), fits[ids[0]]


def changes(seed, k):
    R, F, bad, clean, ids = incident(seed, k)
    log = Compact(R, F, bad)

    def write(ix, target):
        log.revise(ix, log.epoch[ix], log.events[ix], target.ravel()[ix])

    versions = []
    for j in range(6):
        if j in (1, 2):
            write(ids[:1], clean if j == 1 else bad)
        if j >= 3:
            write(ids, clean if j != 4 else bad)
        if j == 1:
            ix = np.array([ids[0], (ids[0] + 1) % clean.size])
            try:
                log.revise(ix, np.zeros(2, int), bad.ravel()[ix], clean.ravel()[ix])
            except ValueError:
                pass
            else:
                raise AssertionError("conflict accepted")
        expect = (clean if j in (3, 5) else bad).ravel().copy()
        if j == 1:
            expect[ids[0]] = clean.ravel()[ids[0]]
        np.testing.assert_array_equal(log.events, expect)
        fit = log.fit()
        full = log.refit()
        assert fit[0] == full[0]
        np.testing.assert_allclose(fit[1], full[1], atol=2.0e-12, rtol=0)
        code = (log.codes, log.mass, log.X)
        for branch in fit[1]:
            np.testing.assert_allclose(
                expand(R, code, branch), v.m.layer(R, branch), atol=3.0e-14, rtol=0
            )
        if j >= 2 and j != 3:
            comp = versions[0 if j != 5 else 3][0]
            assert comp[0] == fit[0]
            np.testing.assert_array_equal(comp[1], fit[1])
        versions.append((fit, full))
    return versions, len(ids)


def trial(seed, k, trained, n, state):
    with patch.object(v, "changes", changes):
        row = b.trial(seed, k, trained, n, state)
    row["info"]["incident"] = [int((seed - 1 + 2 * k) % 4 == v0) for v0 in range(4)]
    return row


def batch(seed):
    trained = a.c.fit(seed + 50)
    state = b.train(seed)
    return [
        list(d.WIDTH),
        [trial(seed + 100 * k, k, trained, 256, state) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
