"""Write actual parser evidence with newly measured conditions to relation memory."""

import argparse
from contextlib import closing
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean
from time import monotonic

import torch

from rtm_function_worlds import descriptor, native_result
from rtm_model.discovery import Discovery, Evidence
from rtm_model.memory import Observation
from rtm_model.qwen import PersistentRTM
from rtm_unlogged_conditions import brier


PROFILES = ("plain", "queue", "batch", "mixed")
POINTS = tuple(product(PROFILES, (0, 1)))
TARGETS = tuple(product((2, 3), PROFILES[1:]))


def policy_source():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE policy(profile TEXT PRIMARY KEY, queued INTEGER, batched INTEGER)")
    db.executemany("INSERT INTO policy VALUES (?, ?, ?)", zip(PROFILES, (0, 1, 0, 1), (0, 0, 1, 1), strict=True))
    return db


def measures(db, profile):
    return db.execute("SELECT queued, batched FROM policy WHERE profile = ?", (profile,)).fetchone()


def execute(db, kind, profile, malformed, defaults, effects, identity):
    a, b = measures(db, profile)
    u, v = effects[kind]
    strict = defaults[kind] ^ (a & u) ^ (b & v)
    return native_result(descriptor(kind, a, b, malformed), bool(strict), identity, target=kind >= 2)


def episode(model, db, number, *, diagnose=False):
    rng = Random(f"rtm/328/fresh-tool-policy/{number}")
    shared = number < 12
    defaults = [rng.randrange(2) for _ in range(4)]
    # Every source offers both contrasts. A target can apply one or neither shared effect.
    effects = [(1, 1), (1, 1)] + ([(1, 1)] * 2 if shared else [rng.choice(((0, 1), (1, 0), (0, 0))) for _ in range(2)])
    capture = [(kind, "plain", malformed, "observation") for kind in range(4) for malformed in (0, 1)]
    capture += [(0, "queue", 1, "observation"), (1, "batch", 1, "observation")]
    raw_grid = [{"profile_length": len(profile), "malformed": malformed} for profile, malformed in POINTS]
    raw = Discovery(raw_grid)
    initial = []
    for index, (kind, profile, malformed, source) in enumerate(capture):
        actual = execute(db, kind, profile, malformed, defaults, effects, f"observed-{number}-{index}")
        initial.append((kind, profile, malformed, source, actual))
        if kind == 0:
            raw.observe(f"source-{index}", Evidence(POINTS.index((profile, malformed)), actual))
    assert raw.needs_measurement()
    probes = [(0, "batch", 1), (1, "queue", 1), (0, "mixed", 1), (1, "mixed", 1)]
    for index, (kind, profile, malformed) in enumerate(probes):
        actual = execute(db, kind, profile, malformed, defaults, effects, f"probe-{number}-{index}")
        initial.append((kind, profile, malformed, "intervention", actual))

    measured_grid = [{"queued": a, "batched": b, "malformed": malformed}
                     for profile, malformed in POINTS for a, b in (measures(db, profile),)]
    structure = [Discovery(measured_grid, compound=True, read_only=("queued", "batched")) for _ in range(4)]
    native_observations = []
    for index, (kind, profile, malformed, source, actual) in enumerate(initial):
        identity = f"observation-{index:02d}"
        structure[kind].observe(identity, Evidence(POINTS.index((profile, malformed)), actual, source))
        native_observations.append(Observation(identity, f"execution-{index:02d}",
                                               descriptor(kind, *measures(db, profile), malformed), actual, source))
    model.memory.replace_observations(native_observations)
    queries = [descriptor(kind, *measures(db, profile), 1) for kind, profile in TARGETS]
    learned = model.predict(queries)
    bare = model.memory.predict(queries)
    assert all(value is not None for value in learned)
    revision_checked = number in (0, 12)
    if revision_checked:
        weights = model.memory._state_relations.clone()
        last = native_observations[-1]
        model.correct(replace(last, rejected=1-last.rejected))
        assert not torch.equal(model.memory._state_relations, weights)
        model.correct(last)
        assert torch.equal(model.memory._state_relations, weights) and learned == model.predict(queries)

    by_request = {(kind, profile, malformed): actual for kind, profile, malformed, _, actual in initial}
    source_effects = (by_request[0, "queue", 1] ^ by_request[0, "plain", 1],
                      by_request[1, "batch", 1] ^ by_request[1, "plain", 1])
    assert all(by_request[k, "mixed", 1] == (by_request[k, "plain", 1] ^ source_effects[0] ^ source_effects[1]) for k in (0, 1))
    exact, literal = [], []
    neutral = model.decode_schema_outcomes()
    for kind, profile in TARGETS:
        assigned = structure[kind].forecast(POINTS.index((profile, 1)))
        literal.append(neutral[assigned] if assigned is not None else None)
        a, b = measures(db, profile)
        exact.append(neutral[by_request[kind, "plain", 1] ^ (a & source_effects[0]) ^ (b & source_effects[1])])
    labels = [execute(db, kind, profile, 1, defaults, effects, f"hold-{number}-{index}")
              for index, (kind, profile) in enumerate(TARGETS)]
    forecasts = {"schema": literal, "shared_exact": exact, "learned": learned, "learned_memory": bare}
    if diagnose:
        contrast = {(0, "queue", 1), (1, "batch", 1)}
        sparse = [row for row, source in zip(native_observations, initial, strict=True)
                  if (source[1:3] == ("plain", 1) or source[:3] in contrast)]
        model.memory.replace_observations(sparse)
        forecasts["sparse"] = model.predict(queries)
        separate = [row for row, source in zip(native_observations, initial, strict=True) if source[1] != "mixed"]
        model.memory.replace_observations(separate)
        forecasts["without_joint"] = model.predict(queries)
        target_rows = []
        for kind, profile in product((2, 3), ("queue", "batch")):
            actual = execute(db, kind, profile, 1, defaults, effects, f"target-contrast-{number}-{kind}-{profile}")
            name = f"target-probe-{kind}-{profile}"
            target_rows.append(Observation(name, name, descriptor(kind, *measures(db, profile), 1), actual, "intervention"))
            by_request[kind, profile, 1] = actual
        compound_queries = [descriptor(kind, *measures(db, "mixed"), 1) for kind in (2, 3)]
        model.memory.replace_observations([*native_observations, *target_rows])
        target_neural = model.predict(compound_queries)
        target_exact = [neutral[by_request[kind, "plain", 1] ^ by_request[kind, "queue", 1] ^ by_request[kind, "batch", 1]]
                        for kind in (2, 3)]
        target_labels = labels[2::3]
        target = {"interventions": len(target_rows), "labels": target_labels, "learned": target_neural, "direct": target_exact,
                  "scores": {"learned": brier(target_neural, target_labels), "direct": brier(target_exact, target_labels)}}
    else:
        target = None
    return {"world": number, "shared_policy": shared, "interventions": len(probes), "revision_checked": revision_checked,
            "labels": labels, "forecasts": forecasts, "scores": {key: brier(values, labels) for key, values in forecasts.items()},
            **({"target_probes": target} if target is not None else {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    begin = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="discovered-memory-328", warmup=False)
    with closing(policy_source()) as db:
        rows = [episode(model, db, i) for i in range(24)]
    reports = {}
    for name, selected in (("shared", rows[:12]), ("different_targets", rows[12:]), ("all", rows)):
        reports[name] = {arm: mean(row["scores"][arm]["brier"] for row in selected) for arm in rows[0]["forecasts"]}
    gain = reports["all"]["schema"] - reports["all"]["learned"]
    passed = gain >= .02 and all(reports[name]["learned"] - reports[name]["shared_exact"] <= .02
                                for name in ("shared", "different_targets"))
    print(json.dumps({"run": 328, "decision": "keep" if passed else "discard", "seconds": monotonic()-begin,
                      "weights_sha256": model.weights_digest, "reports": reports, "schema_gain": gain,
                      "interventions": sum(row["interventions"] for row in rows), "heldout": sum(len(row["labels"]) for row in rows),
                      "approved_customer_cases": 0, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
