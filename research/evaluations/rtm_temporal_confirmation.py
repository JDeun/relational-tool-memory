"""Confirm whether a change in tool behavior outlives an individual execution."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import json
from random import Random
import signal
import sqlite3
from statistics import mean

from rtm_model.discovery import Discovery, Evidence


GRID = [{"size": size} for size in range(41)]
ARMS = ("cumulative", "first_disagreement", "confirmed")


@dataclass(frozen=True)
class Execution:
    point: int
    result: int
    recheck: int | None


def execute(db, size):
    db.execute("DELETE FROM requests")
    try:
        db.execute("INSERT INTO requests(body) VALUES (?)", (bytes(size),))
    except sqlite3.IntegrityError:
        return 1
    return 0


def rebuild(events):
    model = Discovery(GRID)
    for i, (point, result) in enumerate(events):
        model.observe(str(i), Evidence(point, result))
    return model


def learn(arm, frozen, history, events):
    if arm == "cumulative":
        combined = list(history)
        for event in events:
            combined.append((event.point, event.result))
            if event.recheck is not None:
                combined.append((event.point, event.recheck))
        return rebuild(combined), None
    if arm == "first_disagreement":
        start = next((i for i, event in enumerate(events) if event.result != frozen[event.point]), None)
        if start is None:
            return rebuild(history), None
        return rebuild((event.point, event.result) for event in events[start:]), start

    confirmed = [i for i, event in enumerate(events)
                 if event.recheck == event.result and event.result != frozen[event.point]]
    unresolved = any(event.result != frozen[event.point] and event.recheck is None for event in events)
    if not confirmed and not unresolved:
        return rebuild(history), None
    if len({events[i].point for i in confirmed}) < 2:
        return None, None
    start = confirmed[0]
    verified = [(event.point, event.result if event.recheck is None else event.recheck) for event in events[start:]]
    model = rebuild(verified)
    if len({result for _, result in verified}) == 2 and model.survivors():
        return model, start
    return None, None


def predictions_for(arm, frozen, history, events, withheld):
    model, start = learn(arm, frozen, history, events)
    predictions = [None if model is None else model.forecast(point) for point in withheld]
    checkpoints = [learn(arm, frozen, history, events[:i])[1] for i in range(1, len(events) + 1)]
    return predictions, {"first_proposal_at": next((i for i, epoch in enumerate(checkpoints, 1) if epoch is not None), None),
                         "adopted_suffix": start}


def trial(number):
    previous = 13 + number % 10
    direction = 1 if number % 2 else -1
    after = previous + 8 * direction
    kind = "shift" if number < 12 else "transient" if number < 18 else "point-exception"
    seed = (0, previous, previous + 1, len(GRID) - 1)
    withheld = [i for i in range(len(GRID)) if (number + i) % 4 == 0 and i not in seed]
    order = [i for i in range(len(GRID)) if i not in withheld and i not in seed]
    Random(f"rtm/261/{number}").shuffle(order)
    transient = next(i for i in order if (i <= previous) != (i <= after))
    exception = next(i for i in order if 1 < i < previous - 2)
    cap, blocked = previous, -1
    events, rechecks = [], 0
    with closing(sqlite3.connect(":memory:")) as db:
        db.create_function("live_cap", 0, lambda: cap)
        db.create_function("blocked_point", 0, lambda: blocked)
        db.execute("CREATE TABLE requests(body BLOB CHECK(length(body) <= live_cap() AND length(body) != blocked_point()))")
        history = [(point, execute(db, point)) for point in seed]
        frozen = rebuild(history).agreements()
        assert all(result is not None for result in frozen)
        if kind == "shift":
            cap = after
        elif kind == "point-exception":
            blocked = exception
        for point in order:
            temporary = kind == "transient" and point == transient
            if temporary:
                cap = after
            result = execute(db, point)
            if temporary:
                cap = previous
            rerun = result != frozen[point] and rechecks < 4
            events.append(Execution(point, result, execute(db, point) if rerun else None))
            rechecks += int(rerun)
        candidates = {arm: predictions_for(arm, frozen, history, events, withheld) for arm in ARMS}
        labels = [execute(db, point) for point in withheld]
        historical_replay = rebuild(history).agreements() == frozen
    scored = {arm: {"brier": mean(((.5 if p is None else p) - y)**2 for p, y in zip(predictions, labels, strict=True)),
                    "covered": sum(p is not None for p in predictions), **metadata}
              for arm, (predictions, metadata) in candidates.items()}
    return {"kind": kind, "held_out": len(labels), "rechecks": rechecks, "historical_replay": historical_replay,
            "arms": scored}


def main():
    signal.alarm(180)
    by_kind = defaultdict(list)
    for number in range(24):
        by_kind[(row := trial(number))["kind"]].append(row)
    shifts, transient, exceptions = (by_kind[key] for key in ("shift", "transient", "point-exception"))
    aggregate = {kind: {arm: mean(row["arms"][arm]["brier"] for row in rows) for arm in ARMS}
                 for kind, rows in by_kind.items()}
    shifts_promoted = sum(row["arms"]["confirmed"]["adopted_suffix"] is not None for row in shifts)
    false_promotions = sum(row["arms"]["confirmed"]["first_proposal_at"] is not None for row in transient + exceptions)
    withheld_exceptions = sum(row["arms"]["confirmed"]["covered"] == 0 for row in exceptions)
    passed = (shifts_promoted >= 10 and false_promotions == 0 and withheld_exceptions == 6
              and aggregate["shift"]["cumulative"] - aggregate["shift"]["confirmed"] >= .10
              and all(row["arms"]["confirmed"]["brier"] <= .08 for row in shifts)
              and all(row["historical_replay"] for rows in by_kind.values() for row in rows))
    print(json.dumps({"run": 261, "decision": "keep" if passed else "discard", "source": "controlled-native-sqlite",
                      "aggregate_brier": aggregate, "actual_rechecks": sum(row["rechecks"] for rows in by_kind.values()
                                                                           for row in rows),
                      "shifts_promoted": shifts_promoted, "false_promotions": false_promotions,
                      "withheld_single_point_exceptions": withheld_exceptions, "worlds": by_kind}, indent=2))


if __name__ == "__main__":
    main()
