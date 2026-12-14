from contextlib import closing
from itertools import product
import json
from random import Random
import signal
import sqlite3
from time import monotonic

from rtm_model.discovery import Compound, Discovery, Evidence, measurements
from rtm_unlogged_conditions import brier, run


def observed(size, cap, enforced, marker, *, together):
    sql = ("CREATE TABLE batch(data BLOB, cap INTEGER, mode INTEGER, "
           "CHECK(length(data) <= cap OR mode = 0))" if together else
           "CREATE TABLE batch(data BLOB, cap INTEGER, mode INTEGER, CHECK(length(data) < cap AND mode = 0))")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(sql)
        try:
            db.execute("INSERT INTO batch VALUES (?, ?, ?)", (bytes([marker]) * size, cap, enforced))
        except sqlite3.IntegrityError:
            return 1
    return 0


def trial(number):
    rng = Random(f"rtm/222/composition/{number}")
    names = tuple(f"x-{rng.randrange(2**40):010x}" for _ in range(4))
    actions = list(product(range(4), range(4), (0, 1), (0, 1)))
    rng.shuffle(actions)
    points = [dict(measurements(dict(zip(names, (bytes(size), cap, mode, noise), strict=True))))
              for size, cap, mode, noise in actions]

    def execute(index, marker=1):
        size, cap, mode, _ = actions[index]
        return observed(size, cap, mode, marker, together=bool(number % 2))

    initial = {i: execute(i, 0) for i, (_, cap, _, noise) in enumerate(actions) if cap == 2 and noise == 0}
    arms = [run(points, initial, execute, compound=compound, budget=10) for compound in (False, True)]
    held = sorted(set(range(len(actions))) - arms[0][1] - arms[1][1])
    forecasts = [[model.forecast(i) for i in held] for model, _, _ in arms]
    all_forecasts = arms[1][0].agreements()
    expected = [execute(i, 3) for i in held]
    by_case = dict(zip(held, expected, strict=True))
    all_expected = [by_case[i] if i in by_case else execute(i, 3) for i in range(len(actions))]
    whole = all_forecasts == all_expected and any(isinstance(rule, Compound) for rule in arms[1][0].explanation())
    return {"both": whole, "arms": [brier(values, expected) for values in forecasts],
            "probes": [len(seen) - len(initial) for _, seen, _ in arms]}


def outside_grammar():
    rows = tuple(product((0, 1), repeat=5))
    points = [{(f"channel-{i}",): value for i, value in enumerate(row)} for row in rows]
    model = Discovery(points, compound=True)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE vote(a, b, c, d, e, CHECK(a+b+c+d+e < 3))")
        for index, row in enumerate(rows):
            try:
                db.execute("INSERT INTO vote VALUES (?, ?, ?, ?, ?)", row)
                result = 0
            except sqlite3.IntegrityError:
                result = 1
            model.observe(f"call-{index}", Evidence(index, result))
    assert not model.explanation() and not model.survivors() and all(value is None for value in model.agreements())
    return True


def main():
    signal.alarm(300)
    started = monotonic()
    records = [trial(i) for i in range(24)]
    counts = sum(row["arms"][0]["queries"] for row in records)
    means = [sum(row["arms"][i]["brier"] * row["arms"][i]["queries"] for row in records) / counts for i in (0, 1)]
    recovered = sum(row["both"] for row in records)
    passed = means[1] <= 0.02 and means[0] - means[1] >= 0.08 and recovered >= 22
    print(json.dumps({"run": 222, "seconds": monotonic() - started, "worlds": 24, "queries": counts,
                      "recovered": recovered, "singleComparisonBrier": means[0], "composedBrier": means[1],
                      "outsideGrammarAbstained": outside_grammar(), "worldResults": records,
                      "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
