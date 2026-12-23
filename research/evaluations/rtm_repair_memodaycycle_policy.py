"""R8699. Verify receipt access and previous full-panel decisions without targets."""

import numpy as np
import rtm_repair_memodaycycle_data as data
from rtm_repair_memodayepisode_sql import factors
from rtm_repair_memodaystatus_sql import infer
from rtm_repair_memodaysubject_swap import symmetric


def report():
    x, ep = data.read(8695), data.read(8696)
    subject = data.prior.prior
    original = subject.read(8681)
    ledger = subject.read(8682)
    lock = subject.read(8685)
    ids = x["notice"]
    a, b = np.divmod(x["orders"], 4)
    dates = ep["dates"][a]
    observed, expected, old = [], [], []
    for i in range(2):
        raw = data.read(8697 + i)
        np.testing.assert_array_equal(raw["calls"], np.full((128, 4), 24))
        np.testing.assert_array_equal(raw["plan"], x["plan"])
        np.testing.assert_array_equal(raw["warmupCalls"], np.asarray(384))
        misses = raw["misses"].reshape(8, 16, 4)
        desired = np.zeros_like(misses)
        desired[::4] = 8
        np.testing.assert_array_equal(misses, desired)
        pred = lock["prediction"][i, 0]
        table = pred[list(data.COLUMNS)][:, ids, a, b]
        # For a wrong receipt, both signs reverse. Use the archived wrong
        # internal response and swap candidate dates for the direct readers.
        if not np.all((table == dates[None, ..., 0]) | (table == dates[None, ..., 1])):
            raise AssertionError("Output outside both offers")
        table[:, 2::4] = dates[None, 2::4].sum(-1) - table[:, 2::4]
        np.testing.assert_array_equal(
            table[0, 2::4], pred[10, ids[2::4], a[2::4], b[2::4]]
        )
        expected.append(table)
        observed.append(raw["timedPred"].transpose(1, 0, 2).reshape(4, 8, 128))

        # Retain the old text's relationship, while reading exactly the
        # replacement policy's episode, current flags and date candidates.
        before = original["swap"][ids[4]]
        signs = (
            infer(ep["base"], ep["newProbe"], ep["current"])[a[4], b[4]]
            * factors(ledger)[ids[4], a[4]]
        )
        code = 2 * (signs[:, 0] < 0) + (signs[:, 1] < 0)
        trace = subject.read(8683 + i)
        scores = symmetric(trace["score"][0], original["swap"])[before, code]

        def choose(z):
            return np.where(z >= 0, dates[4, :, 0], dates[4, :, 1])

        source = choose(scores)
        write = trace["values"][0, before, source].argmax(-1)
        direct = [
            choose(np.where(lock["role"][i, j, before] >= 0, signs[:, 0], signs[:, 1]))
            for j in (3, 0)
        ]
        old.append(np.stack([write, source, *direct]))
    return {
        "run": 8699,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8681, 8682, 8683, 8684, 8685, 8695, 8696, 8697, 8698)
        ],
        "arms": data.ARMS,
        "layout": "Decisions before truth. Stale reference holds only the old text's cache constant on the replacement pass.",
    }, {
        "observed": np.stack(observed),
        "expected": np.stack(expected),
        "stale": np.stack(old),
    }


if __name__ == "__main__":
    data.io.save(data.file(8699, "policy"), *report())
