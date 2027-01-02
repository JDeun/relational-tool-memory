"""R8838. Public evidence and two matched reliability conditions."""

import sqlite3
from contextlib import closing, contextmanager

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "51b85223a23028547836cba75afd60de162e3031"
NAMES = ("data", "policy", "observe", "score", "verify")
ARMS = ("ignore", "signed", "anchorOnly", "signal")
REGIMES = np.asarray([[0.0, 0.0], [0.5, 0.1], [0.25, 0.35], [0.5, 0.75]])
SEEDS = range(883801, 883865)
SHAPE = (128, 8)
DELAY = 4


def file(n, label):
    if n not in range(8838, 8843) or label != NAMES[n - 8838]:
        raise ValueError("Invalid delayed-feedback study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaystopflip-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8838]), PINS[n])


def _sample(seed):
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.permutation(4), 32)
    p, q = REGIMES[regime].T
    changed = rng.random(SHAPE).argsort(axis=1) < 4
    old = rng.integers(2, size=SHAPE)
    source = old ^ (changed & (rng.random(SHAPE) < p[:, None]))
    first, second = old ^ (rng.random((2, *SHAPE)) < 0.2)
    tie = rng.random(SHAPE).argsort(axis=1)
    a = rng.integers(8, size=SHAPE)
    b = (a + rng.integers(1, 8, size=SHAPE)) % 8
    draw = rng.random(SHAPE)
    severe = draw < q[:, None]
    mild = draw < np.minimum(q[:, None], 0.4)
    error = np.stack([severe, mild])
    return {
        "first": first,
        "second": second,
        "changed": changed.astype(int),
        "tie": tie,
    }, {"regime": regime, "source": source, "probe": source ^ error, "a": a, "b": b}


def generate(index):
    rows = [_sample(seed)[index] for seed in SEEDS]
    return {
        k: np.stack([r[k] for r in rows], axis=int(k == "probe")).astype(np.int8)
        for k in rows[0]
    }


@contextmanager
def channel(*, generate_panel=generate):
    """Deliver only the three registered observations per arm with lagged receipts."""
    hidden = generate_panel(1)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE reading(id INTEGER PRIMARY KEY,a INT,b INT,high INT,low INT)"
        )
        db.executemany(
            "INSERT INTO reading VALUES(?,?,?,?,?)",
            (
                (i, *row)
                for i, row in enumerate(
                    np.stack(
                        [
                            hidden["a"].ravel(),
                            hidden["b"].ravel(),
                            *hidden["probe"].reshape(2, -1),
                        ],
                        axis=1,
                    ).tolist()
                )
            ),
        )
        db.execute("PRAGMA query_only=ON")

        def events():
            for t in range(128):
                queries = (
                    yield None if t < DELAY else hidden["source"][:, t - DELAY].copy()
                )
                if (
                    queries.dtype != bool
                    or queries.shape != (2, 4, 64, 8)
                    or (queries.sum(-1) != 3).any()
                ):
                    raise ValueError("Expected three queries per strategy")
                seen = np.full(queries.shape, -1, dtype=np.int8)
                for condition, arm, stream, j in np.argwhere(queries).tolist():
                    key = (stream * 128 + t) * 8 + j
                    a, b, v = db.execute(
                        "SELECT a,b,CASE WHEN (CASE WHEN ?=0 THEN high ELSE low END)=0 THEN a ELSE b END FROM reading WHERE id=?",
                        (condition, key),
                    ).fetchone()
                    if a == b or v not in (a, b):
                        raise ValueError("Uninformative probe")
                    seen[condition, arm, stream, j] = int(v == b)
                yield seen

        yield events()


def report():
    public = generate(0)
    if len(SEEDS) != 64 or any(x.shape != (64, 128, 8) for x in public.values()):
        raise ValueError("Incorrect study dimensions")
    return {
        "run": 8838,
        "registration": REG,
        "sources": [],
        "seeds": list(SEEDS),
        "layout": "Shared two reports, version and tie order for paired severe and moderate conditions. Hidden transition times and answers.",
    }, public


if __name__ == "__main__":
    io.save(file(8838, "data"), *report())
