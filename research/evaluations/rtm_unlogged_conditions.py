from contextlib import closing
from itertools import product
import json
from random import Random
import signal
import sqlite3
from statistics import mean
from time import monotonic

from rtm_model.discovery import Discovery, Evidence, measurements


CAP = 6


def brier(forecasts, outcomes):
    return {"brier": mean(((0.5 if p is None else p) - y) ** 2 for p, y in zip(forecasts, outcomes, strict=True)),
            "covered": sum(p is not None for p in forecasts), "queries": len(forecasts)}


def run(points, initial, execute, *, relational=True, compound=False, budget=CAP):
    memory = Discovery(points, relational=relational, compound=compound)
    seen = set(initial)
    for index, outcome in initial.items():
        memory.observe(f"original-{index}", Evidence(index, outcome))
    last = None
    for step in range(budget):
        check = memory.plan()
        if check is None:
            break
        received = execute(check.point)
        identity = f"checked-{step}"
        memory.record(identity, check, received)
        seen.add(check.point)
        last = (identity, received)
    return memory, seen, last


def sqlite_result(size, limit, marker, *, inclusive):
    # A native SQLite constraint provides the result. All values use bound arguments.
    op = "<=" if inclusive else "<"
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(f"CREATE TABLE sample(body BLOB, quota INTEGER, CHECK(length(body) {op} quota))")
        try:
            db.execute("INSERT INTO sample VALUES (?, ?)", (bytes([marker]) * size, limit))
        except sqlite3.IntegrityError:
            return 1
    return 0


def trial(number):
    rng = Random(f"rtm/218/sqlite/{number}")
    payload_name, policy_name, distractor = (f"field-{rng.randrange(2**40):010x}" for _ in range(3))
    inclusive = bool(number % 2)
    actions = list(product(range(5), range(5), (0, 1)))
    rng.shuffle(actions)
    points = [dict(measurements({"request": {payload_name: bytes(size), distractor: mode},
                                 "context": {policy_name: cap}})) for size, cap, mode in actions]

    def execute(index, marker=2):
        size, limit, _ = actions[index]
        return sqlite_result(size, limit, marker, inclusive=inclusive)

    historical = (i for i, (_, limit, mode) in enumerate(actions) if limit == 2 and mode == 0)
    observed = {index: execute(index, 1) for index in historical}
    models = [run(points, observed, execute, relational=relational) for relational in (False, True)]
    control, candidate = (row[0] for row in models)
    holdout = sorted(set(range(len(points))) - models[0][1] - models[1][1])
    forecasts = [[memory.forecast(index) for index in holdout] for memory in (control, candidate)]
    labels = [execute(index, 3) for index in holdout]
    outcome = [brier(prediction, labels) for prediction in forecasts]
    policy = ("value", "context", policy_name)
    payload = ("length", "request", payload_name)
    verified = any({term.name, term.threshold} == {policy, payload} for term in candidate.explanation())
    raw_queries = [candidate.forecast(i) for i in range(len(points))]
    assert models[1][2] is not None
    identity, value = models[1][2]
    candidate.correct(identity, 1 - value)
    assert raw_queries != [candidate.forecast(i) for i in range(len(points))]
    candidate.correct(identity, value)
    assert raw_queries == [candidate.forecast(i) for i in range(len(points))]
    return {"verifiedNewCondition": verified, "holdout": outcome,
            "probes": [len(row[1]) - len(observed) for row in models]}


def unresolved():
    audit = []
    for inclusive in (False, True):
        # When the quota goes unmeasured, opposing results for identical recorded inputs disprove this grammar.
        memory = Discovery([{"size": 2}, {"size": 2}, {"size": 3}])
        for i, limit in enumerate((1, 4)):
            memory.observe(f"execution-{i}", Evidence(i, sqlite_result(2, limit, 1, inclusive=inclusive)))
        audit.append(memory.survivors() == () and memory.explanation() == () and memory.forecast(2) is None)
    assert all(audit)
    return audit


def main():
    signal.alarm(300)
    started = monotonic()
    records = [trial(number) for number in range(24)]
    weights = [row["holdout"][0]["queries"] for row in records]
    arms = [sum(weight * row["holdout"][i]["brier"] for weight, row in zip(weights, records, strict=True)) / sum(weights)
            for i in (0, 1)]
    verified = sum(row["verifiedNewCondition"] for row in records)
    passed = verified >= 22 and arms[0] - arms[1] >= 0.08
    print(json.dumps({"run": 218, "seconds": monotonic() - started, "worlds": len(records), "holdoutCalls": sum(weights),
                      "verified": verified, "brier": {"singleField": arms[0], "comparisons": arms[1]},
                      "exactCorrection": True, "unresolvedIfUnmeasured": unresolved(),
                      "worldResults": records, "decision": "keep" if passed else "discard"}, indent=2))


if __name__ == "__main__":
    main()
