"""Replay confirmed time-dependent tool behavior through the persistent Qwen service."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from random import Random
import secrets
import signal
import sqlite3
from statistics import mean
from tempfile import TemporaryDirectory

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve
from rtm_service.ledger import Ledger
from rtm_temporal_confirmation import Execution, GRID, execute, learn, rebuild
from rtm_unlogged_conditions import brier


WORLDS = ((12, 21, "shift"), (26, 17, "shift"), (14, 20, "shift"), (21, 15, "shift"),
          (19, 26, "transient"), (16, 22, "point-exception"))


def open_tool(state):
    db = sqlite3.connect(":memory:")
    db.create_function("active_weight", 0, lambda: 2 * state["cap"] + 1)
    db.create_function("exception", 0, lambda: state["forbidden"])
    db.execute("CREATE TABLE requests(body BLOB CHECK(2 * length(body) + 1 <= active_weight() "
               "AND length(body) != exception()))")
    return db


def capture(number, old, new, kind):
    seed = (0, old, old + 1, len(GRID) - 1)
    candidates = [i for i in range(len(GRID)) if i not in seed]
    holdout = sorted(candidates, key=lambda i: ((i + number) % 4, i))[:10]
    order = [i for i in candidates if i not in holdout]
    Random(f"rtm/262/{number}").shuffle(order)
    transient = next(i for i in order if (i <= old) != (i <= new))
    exception = next(i for i in order if 1 < i < old - 2)
    state = {"cap": old, "forbidden": -1}
    timeline, checks = [], 0
    with closing(open_tool(state)) as db:
        historical = [(i, execute(db, i)) for i in seed]
        frozen = rebuild(historical).agreements()
        if kind == "shift":
            state["cap"] = new
        if kind == "point-exception":
            state["forbidden"] = exception
        for point in order:
            if kind == "transient" and point == transient:
                state["cap"] = new
                actual = execute(db, point)
                state["cap"] = old
            else:
                actual = execute(db, point)
            rechecked = None
            if actual != frozen[point] and checks < 4:
                rechecked = execute(db, point)
                checks += 1
            timeline.append(Execution(point, actual, rechecked))
        model, after = learn("confirmed", frozen, historical, timeline)
        selected = "successor" if after is not None else "past" if model is not None else None
        successor = [] if after is None else [(item.point, item.result if item.recheck is None else item.recheck)
                                              for item in timeline[after:]]
    return {"historical": historical, "successor": successor, "selected": selected, "holdout": holdout,
            "tool_state": state, "rechecks": checks, "kind": kind}


def forecasts(client, scope, schema, points):
    answers = []
    for point in points:
        status, answer = client.request("POST", f"{API}/{scope}/forecast", {
            "schema_sha256": schema.digest, "payload": {"blocks": point}, "context": {},
        })
        assert status == 200
        answers.append(answer)
    return answers


def record(writer, scope, schema, rows):
    for i, (point, truth) in enumerate(rows):
        append(writer, scope, event(schema, f"actual-{i}", i, "observe", point=point, rejected=truth))


def probability(answers):
    return [row.get("probability") for row in answers]


def evaluate(reader, writer, schema, scenarios):
    results, frozen = [], {}
    for i, scenario in enumerate(scenarios):
        past, successor = f"past-{i}", f"successor-{i}"
        record(writer, past, schema, scenario["historical"])
        held = scenario["holdout"]
        prior = forecasts(reader, past, schema, held)
        record(writer, successor, schema, scenario["successor"])
        current = forecasts(reader, successor, schema, held)
        with closing(open_tool(scenario["tool_state"])) as tool:
            outcomes = [execute(tool, point) for point in held]
        decision = scenario["selected"]
        choice = current if decision == "successor" else prior if decision == "past" else [dict() for _ in held]
        exact = None
        if decision == "successor":
            count = len(scenario["successor"])
            point, truth = scenario["successor"][-1]
            pre_change = probability(forecasts(reader, successor, schema, [point]))
            append(writer, successor, event(schema, "incorrect", count, "correct", target=f"actual-{count-1}",
                                            rejected=1 - truth))
            changed = probability(forecasts(reader, successor, schema, [point]))
            append(writer, successor, event(schema, "restored", count+1, "correct", target=f"actual-{count-1}",
                                            rejected=truth))
            restored = forecasts(reader, successor, schema, held)
            exact = (changed != pre_change and probability(restored) == probability(current)
                     and probability(forecasts(reader, successor, schema, [point])) == pre_change)
            current = restored
        assert forecasts(reader, past, schema, held) == prior
        frozen[past], frozen[successor] = (held, prior), (held, current)
        results.append({"kind": scenario["kind"], "selected": decision, "rechecks": scenario["rechecks"],
                        "fixed_past": brier(probability(prior), outcomes), "candidate": brier(probability(choice), outcomes),
                        "held_out": len(held), "correction_restored": exact})
    return results, frozen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(360)
    schema = ToolSchema({"type": "object", "properties": {"blocks": {"type": "integer"}},
                         "required": ["blocks"], "additionalProperties": False})
    scenarios = [capture(i, *world) for i, world in enumerate(WORLDS)]
    with TemporaryDirectory(prefix="rtm-temporal-product-") as temp:
        directory = Path(temp)
        database = directory / "evidence.sqlite3"
        manifest = directory / "manifest.json"
        points = [{"payload": {"blocks": point}, "context": {}} for point in range(len(GRID))]
        manifest.write_text(json.dumps({"scopes": [
            {"name": f"{scope}-{i}", "schema": schema.document, "compound": False, "points": points}
            for i in range(len(scenarios)) for scope in ("past", "successor")
        ]}))
        viewer, writer = (secrets.token_hex(24) for _ in range(2))
        for name, token in (("viewer", viewer), ("executor", writer)):
            (directory / name).write_text(token)
        common = ("--checkpoint", str(args.checkpoint), "--memory-weights", str(args.weights),
                  "--schema-manifest", str(manifest))
        with serve(directory, common, database, viewer, writer) as (_, read, write):
            rows, frozen = evaluate(read, write, schema, scenarios)
        records = {scope: Ledger(database).get(scope) for scope in frozen}
        with serve(directory, common, database, viewer, writer) as (_, read, _):
            recovered = all(forecasts(read, scope, schema, held) == forecast for scope, (held, forecast) in frozen.items())
        journal_exact = records == {scope: Ledger(database).get(scope) for scope in frozen}

    shifts = [row for row in rows if row["kind"] == "shift"]
    gain = mean(row["fixed_past"]["brier"] - row["candidate"]["brier"] for row in shifts)
    passed = (all(row["selected"] == "successor" and row["correction_restored"]
                  and row["candidate"]["brier"] <= .08 for row in shifts) and gain >= .10
              and [row["selected"] for row in rows[4:]] == ["past", None] and recovered and journal_exact)
    print(json.dumps({"run": 262, "decision": "keep" if passed else "discard", "mean_shift_brier_gain": gain,
                      "recovered": recovered, "journal_unchanged_after_restart": journal_exact,
                      "results": rows}, indent=2))


if __name__ == "__main__":
    main()
