"""R8785. Public evidence and delayed, hidden locker outcomes."""

import sqlite3
from contextlib import closing, contextmanager

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "211ca00f4a5c9df25090eeb5d32f2c186560c357"
NAMES = ("data", "policy", "observe", "score", "verify")
ARMS = ("ordered", "explore16", "explore4", "watch16", "watch4", "signal", "selective")
REGIMES = np.asarray([[0.0, 0.0], [0.5, 0.1], [0.25, 0.35], [0.5, 0.75]])
SEEDS = range(878501, 878597)
SHAPE = (128, 8)
DELAY = 4


def file(n, label):
    if n not in range(8785, 8790) or label != NAMES[n - 8785]:
        raise ValueError("Invalid delayed-feedback study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymonitor-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8785]), PINS[n])


def _sample(seed):
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.permutation(4), 32)
    p, q = REGIMES[regime].T
    if seed >= 878549:
        q[regime == 3] = 0.4
    changed = rng.random(SHAPE).argsort(axis=1) < 4
    old = rng.integers(2, size=SHAPE)
    source = old ^ (changed & (rng.random(SHAPE) < p[:, None]))
    first, second = old ^ (rng.random((2, *SHAPE)) < 0.2)
    tie = rng.random(SHAPE).argsort(axis=1)
    a = rng.integers(8, size=SHAPE)
    b = (a + rng.integers(1, 8, size=SHAPE)) % 8
    error = rng.random(SHAPE) < q[:, None]
    return {
        "first": first,
        "second": second,
        "changed": changed.astype(int),
        "tie": tie,
    }, {"regime": regime, "source": source, "probe": source ^ error, "a": a, "b": b}


def generate(index):
    rows = [_sample(seed)[index] for seed in SEEDS]
    return {k: np.stack([r[k] for r in rows]).astype(np.int8) for k in rows[0]}


@contextmanager
def channel():
    """Only query choices may read a current order. Release all sources with lag."""
    truth = generate(1)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, a INT, b INT, side INT)"
        )
        db.executemany(
            "INSERT INTO orders VALUES (?,?,?,?)",
            (
                (i, *row)
                for i, row in enumerate(
                    np.stack(
                        [truth[k].ravel() for k in ("a", "b", "probe")], 1
                    ).tolist()
                )
            ),
        )
        db.execute("PRAGMA query_only=ON")

        def events():
            for t in range(SHAPE[0]):
                released = None if t < DELAY else truth["source"][:, t - DELAY].copy()
                queries = yield released
                if (
                    queries.shape != (len(ARMS), len(SEEDS), 8)
                    or queries.dtype != bool
                    or np.any(queries.sum(-1) > 3)
                ):
                    raise ValueError("Unexpected probe budget")
                seen = np.full(queries.shape, -1, dtype=np.int8)
                for arm, stream, j in np.argwhere(queries).tolist():
                    key = (stream * SHAPE[0] + t) * 8 + j
                    a, b, answer = db.execute(
                        "SELECT a,b,CASE WHEN side=0 THEN a ELSE b END FROM orders WHERE id=?",
                        (key,),
                    ).fetchone()
                    if a == b or answer not in (a, b):
                        raise ValueError("Indistinguishable probe")
                    seen[arm, stream, j] = int(answer == b)
                yield seen

        yield events()


def report():
    return {
        "run": 8785,
        "registration": REG,
        "sources": [],
        "seeds": list(SEEDS),
        "layout": "96 streams x 128 batches x 8 policies. Prior reports, version flags and tie ranks only.",
    }, generate(0)


if __name__ == "__main__":
    io.save(file(8785, "data"), *report())
