"""R8790. Public evidence and delayed, hidden locker outcomes."""

import sqlite3
from contextlib import closing, contextmanager

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "9bd65a92ebb72dcb9ee10e67c9c88995ad3e58be"
NAMES = ("data", "policy", "observe", "score", "verify")
ARMS = ("ordered", "explore16", "explore4", "watch16", "watch4", "resume16", "resume4")
REGIMES = np.asarray([[0.0, 0.0], [0.5, 0.1], [0.25, 0.35], [0.5, 0.75]])
SEEDS = range(879001, 879097)
SHAPE = (128, 8)
DELAY = 4


def file(n, label):
    if n not in range(8790, 8795) or label != NAMES[n - 8790]:
        raise ValueError("Invalid delayed-feedback study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayspare-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8790]), PINS[n])


def _sample(seed, *, split=879049):
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.permutation(4), 32)
    p, q = REGIMES[regime].T
    if seed >= split:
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


def generate(index, seeds=SEEDS):
    rows = [_sample(seed, split=seeds[48])[index] for seed in seeds]
    return {k: np.stack([r[k] for r in rows]).astype(np.int8) for k in rows[0]}


@contextmanager
def channel(seeds=SEEDS):
    """Only query choices may read a current order. Release all sources with lag."""
    truth = generate(1, seeds)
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
        "run": 8790,
        "registration": REG,
        "sources": [],
        "seeds": list(SEEDS),
        "layout": "96 streams x 128 batches x 8 policies. Prior reports, version flags and tie ranks only.",
    }, generate(0)


if __name__ == "__main__":
    io.save(file(8790, "data"), *report())
