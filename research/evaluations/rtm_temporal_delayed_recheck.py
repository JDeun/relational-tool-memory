"""Test whether rechecks separated by tool activity reject a shared temporary shift."""

from collections import defaultdict
from contextlib import closing
import json
import signal
import sqlite3
from statistics import mean

from rtm_model.discovery import Evidence
from rtm_temporal_confirmation import Execution, GRID, execute, learn, rebuild
from rtm_unlogged_conditions import brier


def refine(db, model, allowed):
    probed = []
    for step in range(4):
        survivors = model.survivors()
        options = []
        for point in sorted(set(allowed) - set(probed)):
            rejected = sum(bool(mask & (1 << point)) for mask in survivors)
            if 0 < rejected < len(survivors):
                options.append((max(rejected, len(survivors) - rejected), point))
        if not options:
            break
        _, point = min(options)
        model.observe(f"refine-{step}", Evidence(point, execute(db, point), "intervention"))
        probed.append(point)
    return len(probed)


def trial(number, kind, *, more_evidence=False):
    old = 14 + (5 * number) % 10 if more_evidence else 13 + (3 * number) % 11
    change = 10 + number % 3 if more_evidence else 7 + number % 2
    new = old + change * (-1 if number % 2 else 1)
    release_tick = 7
    first_proposal = None
    delayed_proposal = None
    state = "past"
    timeline, extra, early = [], 0, 0
    cap = old
    with closing(sqlite3.connect(":memory:")) as db:
        db.create_function("live_cap", 0, lambda: cap)
        db.execute("CREATE TABLE requests(body BLOB CHECK(length(body) <= live_cap()))")
        history = [(point, execute(db, point)) for point in (0, old, old + 1, 40)]
        frozen = rebuild(history).agreements()
        boundary = max(point for point, result in enumerate(frozen) if result == 0)
        if kind != "stable":
            cap = new
        flow = (2, 38, boundary - 2, boundary + 3, boundary - 3, boundary + 2,
                4, 36, 5, 35, 6, 34, 7, 33)
        witnesses = ()
        for tick, point in enumerate(flow):
            if kind == "burst" and tick == release_tick:
                cap = old
            actual = execute(db, point)
            recheck = None
            if first_proposal is None and actual != frozen[point] and early < 4:
                recheck = execute(db, point)
                early += 1
            timeline.append(Execution(point, actual, recheck))
            if first_proposal is None:
                model, after = learn("confirmed", frozen, history, timeline)
                if after is not None:
                    first_proposal = tick, model, after
                    verified = (row for row in timeline if row.result == row.recheck and row.result != frozen[row.point])
                    witnesses = tuple(verified)[:2]
                    state = "pending"
            elif state == "pending" and tick - first_proposal[0] == 5:
                later = [(row.point, execute(db, row.point)) for row in witnesses]
                extra = len(later)
                if all(value == row.result for (_, value), row in zip(later, witnesses, strict=True)):
                    after = first_proposal[2]
                    evidence = [(row.point, row.result if row.recheck is None else row.recheck) for row in timeline[after:]]
                    candidate = rebuild((*evidence, *later))
                    if candidate.survivors():
                        delayed_proposal = tick, candidate
                        state = "changed"
                    else:
                        state = "unresolved"
                elif all(value == frozen[point] for point, value in later):
                    state = "past"
                else:
                    state = "unresolved"

        withheld = sorted(set(range(len(GRID))) - set(flow) - {point for point, _ in history})
        probes = ()
        if more_evidence:
            probes = [point for point in withheld if (point + number) % 2]
            withheld = sorted(set(withheld) - set(probes))
        prior = [frozen[point] for point in withheld]
        immediate = prior if first_proposal is None else [first_proposal[1].forecast(point) for point in withheld]
        delayed = ([delayed_proposal[1].forecast(point) for point in withheld] if delayed_proposal is not None else
                   prior if state == "past" else [None] * len(withheld))
        refined, extra_probes = delayed, 0
        if more_evidence and delayed_proposal is not None:
            adjusted = delayed_proposal[1]
            extra_probes = refine(db, adjusted, probes)
            refined = [adjusted.forecast(point) for point in withheld]
        labels = [execute(db, point) for point in withheld]
    result = {"first_tick": first_proposal[0] if first_proposal else None,
              "delayed_tick": delayed_proposal[0] if delayed_proposal else None, "final_state": state,
              "initial_rechecks": early, "delayed_rechecks": extra, "immediate": brier(immediate, labels),
              "delayed": brier(delayed, labels)}
    if more_evidence:
        result.update(extra_probes=extra_probes, refined=brier(refined, labels))
    return result


def main():
    signal.alarm(180)
    cohorts = {kind: [trial(number, kind) for number in range(8)] for kind in ("durable", "burst", "stable")}
    promotions = {kind: {arm: sum(row[tick] is not None for row in rows)
                         for arm, tick in (("immediate", "first_tick"), ("delayed", "delayed_tick"))}
                  for kind, rows in cohorts.items()}
    means = {kind: {arm: mean(row[arm]["brier"] for row in rows) for arm in ("immediate", "delayed")}
             for kind, rows in cohorts.items()}
    maximum_rechecks = max(row["delayed_rechecks"] for cases in cohorts.values() for row in cases)
    passed = (promotions["burst"]["immediate"] >= 6 and promotions["burst"]["delayed"] == 0
              and promotions["stable"]["delayed"] == 0 and promotions["durable"]["delayed"] >= 7
              and maximum_rechecks <= 2 and all(row["delayed"]["brier"] <= .08 for row in cohorts["durable"]))
    print(json.dumps({"run": 264, "decision": "keep" if passed else "discard", "promotions": promotions,
                      "mean_brier": means, "max_delayed_rechecks": maximum_rechecks, "cohorts": cohorts}, indent=2))


if __name__ == "__main__":
    main()
