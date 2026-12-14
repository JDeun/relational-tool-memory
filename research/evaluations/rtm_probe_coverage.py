"""Compare exhaustive bounded probe selectors on actual SQLite constraints."""

from contextlib import closing
import argparse
from itertools import product
import json
from operator import and_, or_
from functools import reduce
from random import Random
import signal
import sqlite3
from time import monotonic

from rtm_model.discovery import Check, Discovery, Evidence
from rtm_model.tool_schema import ToolSchema
from rtm_schema_categorical import DECLARATION, MODES


SCHEMA = ToolSchema(DECLARATION, categorical=True)


def disagreements(masks, pending):
    ever = reduce(or_, masks)
    always = reduce(and_, masks)
    return ((ever ^ always) & pending).bit_count()


class CoverageDiscovery(Discovery):
    @staticmethod
    def objective(rejects, accepts, pending):
        return max(disagreements(rejects, pending), disagreements(accepts, pending))

    def plan(self):
        survivors = self.survivors()
        seen = {event.point for event in self._events.values()}
        pending = self._grid_mask ^ sum(1 << point for point in seen)
        options = []
        for anchor in sorted(seen):
            for point in self._near[anchor]:
                if point in seen:
                    continue
                rejects = [mask for mask in survivors if mask & (1 << point)]
                accepts = [mask for mask in survivors if not mask & (1 << point)]
                if not rejects or not accepts:
                    continue
                ambiguity = self.objective(rejects, accepts, pending)
                options.append((ambiguity, max(len(rejects), len(accepts)), point, anchor))
        if not options:
            return None
        _, _, point, anchor = min(options)
        return Check(self.revision, anchor, point, self._epoch)


class ExpectedCoverageDiscovery(CoverageDiscovery):
    @staticmethod
    def objective(rejects, accepts, pending):
        return len(rejects) * disagreements(rejects, pending) + len(accepts) * disagreements(accepts, pending)


def trial(index, run_id, candidate):
    rng = Random(f"rtm/{run_id}/coverage/{index}")
    modes = list(MODES)
    rng.shuffle(modes)
    forbidden, comparison = modes[:2]
    cap = 1 + (index // 2) % (4 if run_id == 248 else 3)
    both = index % 2 == 0
    commands = list(product(modes, range(7 if run_id == 248 else 6)))
    rng.shuffle(commands)
    points = [SCHEMA.measure({"job": {"operation": name, "units": units}}, context={}) for name, units in commands]
    first_size = cap + int(both)
    observed = [commands.index((name, first_size)) for name in (forbidden, comparison)]

    def execute(ind):
        name, units = commands[ind]
        condition = "AND" if both else "OR"
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(f"""CREATE TABLE job(op TEXT, units INTEGER, blocked TEXT, quota INTEGER,
                       CHECK(NOT (op = blocked {condition} units > quota)))""")
            try:
                db.execute("INSERT INTO job VALUES (?, ?, ?, ?)", (name, units, forbidden, cap))
            except sqlite3.IntegrityError:
                return 1
        return 0

    initial = {i: execute(i) for i in observed}
    attempted, memories = set(observed), {}
    for model in (Discovery, candidate):
        memory = model(points, compound=True)
        for point, outcome in initial.items():
            memory.observe(f"seed-{point}", Evidence(point, outcome))
        for step in range(4):
            plan = memory.plan()
            if plan is None:
                break
            memory.record(f"probe-{step}", plan, execute(plan.point))
            attempted.add(plan.point)
        memories[model.__name__] = memory
    withheld = sorted(set(range(len(commands))) - attempted)
    truths = [execute(i) for i in withheld]
    scores = {}
    for name, memory in memories.items():
        forecasts = [memory.forecast(i) for i in withheld]
        forecasts = [None if value is None else (0.1, 0.9)[value] for value in forecasts]
        scores[name] = {"covered": sum(value is not None for value in forecasts),
                        "squaredError": sum(((0.5 if p is None else p) - y)**2 for p, y in zip(forecasts, truths, strict=True))}
    return {"connective": "and" if both else "or", "withheld": len(withheld), "scores": scores}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-coverage", action="store_true")
    args = parser.parse_args()
    run_id = 248 if args.expected_coverage else 247
    candidate = ExpectedCoverageDiscovery if args.expected_coverage else CoverageDiscovery
    signal.alarm(300)
    began = monotonic()
    trials = [trial(i, run_id, candidate) for i in range(24)]
    count = sum(row["withheld"] for row in trials)
    report = {}
    for name, key in (("current", "Discovery"), ("candidate", candidate.__name__)):
        report[name] = {"coverage": sum(row["scores"][key]["covered"] for row in trials) / count,
                        "brier": sum(row["scores"][key]["squaredError"] for row in trials) / count}
    old, new = report["current"], report["candidate"]
    accepted = new["coverage"] - old["coverage"] >= 0.08 and new["brier"] - old["brier"] <= 0.003
    print(json.dumps({"run": run_id, "seconds": monotonic() - began, "decision": "keep" if accepted else "discard",
                      "withheld": count, **report, "trials": trials}, indent=2))


if __name__ == "__main__":
    main()
