"""R8833. Public evidence and blinded reliability changes for train announcements."""

import sqlite3
from contextlib import closing, contextmanager

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "13786e793a8f81e529071e021daacbae6da83b06"
NAMES = ("data", "policy", "observe", "score", "verify")
ARMS = ("first", "always", "lower", "ignore", "signed", "random")
REGIMES = np.asarray([[0.0, 0.0], [0.5, 0.1], [0.25, 0.35], [0.5, 0.75]])
SEEDS = range(883301, 883365)
SHAPE = (128, 8)
DELAY = 4


def file(n, label):
    if n not in range(8833, 8838) or label != NAMES[n - 8833]:
        raise ValueError("Invalid delayed-feedback study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayopposite-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8833]), PINS[n])


def _sample(seed):
    from rtm_repair_memodayadaptive_data import _sample as sample

    return sample(seed)


def generate(index):
    rows = [_sample(seed)[index] for seed in SEEDS]
    raw = {k: np.stack([r[k] for r in rows]).astype(np.int8) for k in rows[0]}
    if index == 0:
        raw["randomRank"] = (
            np.random.default_rng(883401)
            .random(raw["tie"].shape)
            .argsort(-1)
            .astype(np.int8)
        )
    return raw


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
                    queries.shape != (1, len(SEEDS), 8)
                    or queries.dtype != bool
                    or np.any(queries.sum(-1) != 3)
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
    if len(SEEDS) != 64:
        raise ValueError("Expected 64 preregistered streams")
    return {
        "run": 8833,
        "registration": REG,
        "sources": [],
        "seeds": list(SEEDS),
        "routingSeed": 883401,
        "layout": "64 streams x 128 batches x 8 policies. Prior reports, version flags and tie ranks only.",
    }, generate(0)


if __name__ == "__main__":
    io.save(file(8833, "data"), *report())
