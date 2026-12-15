"""Compare executed role provenance with native follow-ups on new environments."""

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch
from rtm_competing_relation_probes import AXES
from rtm_directional_transport_holdout import Payload, http_tool, mcp_tool, stdio
from rtm_discovered_learned_memory import PROFILES
from rtm_executed_route_provider import (
    alternate,
    checked,
    execute,
    opaque_store,
    payload,
)
from rtm_executed_route_transfer import capture_native, run_action
from rtm_joint_role_information import conditional_states
from rtm_joint_role_training import restore, source_effects
from rtm_joint_role_transfer import (
    connected_tables,
    install,
    learned_joint,
    plan,
    worlds,
)
from rtm_learned_competing_readout import FROZEN
from rtm_learned_source_acquisition import observation, seal
from rtm_ordered_stage_transfer import capture, predict, validate_native
from rtm_partial_source_transfer import ARCHITECTURES
from rtm_sparse_policy_transfer import TARGETS, restore_training
from rtm_stage_operation_information import marginal, value_of_information
from rtm_stage_operation_transfer import MODELS, report
from rtm_workload_probe_transport import ROUTE, TRANSPORTS


class RolePayload(Payload):
    read_roles: Literal[0, 1, 2, "all"] | None = None


API = {"openapi": "3.1.0", "info": {"title": "Executed role lineage diagnostic", "version": "1"}, "paths": {ROUTE: {
    "post": {"requestBody": {"content": {"application/json": {"schema": RolePayload.model_json_schema()}}}}}}}


def resolve(database, **arguments):
    world, kind = arguments["world"], arguments["kind"]
    requested = arguments.get("read_roles")
    cell = PROFILES.index(arguments["profile"])
    if requested is not None and (arguments["malformed"] or cell != 3 or kind not in TARGETS):
        raise ValueError("Role lineage is available only on the approved benign diagnostic.")
    executed = []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        store, = db.execute("SELECT executed FROM routing WHERE world=? AND kind=?", (world, kind)).fetchone()

        def apply(payload, expected):
            if kind not in TARGETS or store != opaque_store(world, "shared"):
                return validate_native(payload, expected)
            reference = db.execute("SELECT kind, strict FROM entries WHERE world = ? AND store = ? AND kind IN (0, 1) ORDER BY kind, cell",
                                   (world, store)).fetchall()
            sources = tuple(tuple(rule for owner, rule in reference if owner == index) for index in (0, 1))
            anchor, = db.execute("SELECT strict FROM entries WHERE world=? AND kind=? AND store=? AND cell=0",
                                 (world, kind, store)).fetchone()
            assignment, residual = db.execute("SELECT assignment, residual FROM active_roles WHERE world=? AND kind=?",
                                              (world, kind)).fetchone()
            source = source_effects(sources, kind, anchor)
            current = anchor
            for axis, identifier in enumerate(assignment):
                if AXES[axis][cell]:
                    role = int(identifier)
                    current ^= source[role] ^ ((residual >> axis) & 1)
                    if requested == "all" or requested == axis:
                        executed.append([axis, role])
            assert current == expected
            return validate_native(payload, current)

        response = execute(db, arguments, validate=apply)
    if requested is not None:
        response["executed_roles"] = executed
    return response


def observe_followup(db, tools, counts, calibration, item):
    row, visible, records, _ = item
    action = row["afterFirst"]["following"]
    label, _ = run_action(db, tools, counts, row, action, f"role-normal-{row['world']}", calibration)
    kind, cell = divmod(action, 4)
    known = [items.copy() for items in visible]
    known[kind][cell] = label
    evidence = (*records, observation(f"follow-{row['world']}", kind, cell, 1, label))
    return {**row, "afterSecond": label}, known, evidence


def plan_third(item):
    row, known, evidence = item
    attached = row["afterFirst"]["attached"]
    states = list(conditional_states(known, row["target"], attached, known_mixture=False))
    queries = row["queries"]
    weight, prior = marginal(states, queries)
    available = [point for point in row["approvedNative"] if point != row["afterFirst"]["following"]]
    assert available
    gains = {point: value_of_information(states, lambda state: state[0][point], queries, weight, prior) for point in available}
    native = min(available, key=lambda point: (-gains[point], point))
    if attached:
        axis_scores = [value_of_information(states, lambda state: state[1][axis], queries, weight, prior) for axis in range(3)]
        axis = min(range(3), key=lambda i: (-axis_scores[i], i))
        actions = {"ordinary": ("native", native), "single": ("role", axis), "full": ("role", "all")}
    else:
        actions = dict.fromkeys(("ordinary", "single", "full"), ("native", native))
    return {**row, "afterSecondPlan": actions}, known, evidence, states


def take(db, tools, counts, row, action, label):
    mode, requested = action
    world, target = row["world"], row["target"]
    if mode == "native":
        return run_action(db, tools, counts, row, requested, f"role-third-{label}-{world}", {})
    arguments = {**payload(world, target, 3, 0, f"trace-role-read-{label}-{world}"), "read_roles": requested}
    transport = TRANSPORTS[(world + target) % 2]
    counts[transport] += 1
    receipt = tools[transport](arguments)
    outcome, store = checked(receipt, arguments)
    executed = receipt["executed_roles"]
    axes = list(range(3)) if requested == "all" else [requested]
    assert outcome == 0 and store == row["sourceStore"] and [axis for axis, _ in executed] == axes
    assert all(source in range(3) for _, source in executed) and len(set(source for _, source in executed)) == len(axes)
    return tuple(source for _, source in executed), receipt


def signature(action, state):
    mode, requested = action
    if mode == "native":
        return state[0][requested]
    return state[1] if requested == "all" else (state[1][requested],)


def totals(states):
    result = Counter()
    for table, _, _, mass in states:
        result[table] += mass
    return result


def read_learned(row, models, frozen, known, records, initial, accepted, action, result):
    mode, point = action
    if mode == "native":
        kind, cell = divmod(point, 4)
        known = [values.copy() for values in known]
        known[kind][cell] = result
        records = (*records, observation("third-native", kind, cell, 1, result))
    before = Counter()
    after = Counter()
    for bits, mass in initial.items():
        before[bits[8:]] += mass
    for bits, mass in accepted.items():
        after[bits[8:]] += mass
    forecasts = {}
    for name, joint in learned_joint(models, frozen, known, records).items():
        if name not in models:
            continue
        states = connected_tables(known, [((None,) * 8, joint)], row["target"], row["afterFirst"]["attached"])
        if mode == "role":
            states = {bits: mass * after[bits[8:]] / before[bits[8:]] for bits, mass in states.items() if after[bits[8:]]}
        forecasts[name] = predict(states, row["queries"])
    return forecasts


def finish(db, tools, counts, models, frozen, item):
    row, known, records, states = item
    actions = row["afterSecondPlan"]
    initial = totals(states)
    observed = {}
    direct = {}
    for name, action in actions.items():
        if action not in observed:
            observed[action] = take(db, tools, counts, row, action, name)
        result = observed[action][0]
        direct[name] = totals(state for state in states if signature(action, state) == result)
        assert direct[name]
    action = actions["full"]
    result = observed[action][0]
    forecasts = {name: predict(distribution, row["queries"]) for name, distribution in direct.items()}
    learned = read_learned(row, models, frozen, known, records, initial, direct["full"], action, result)
    alternatives = Counter()
    for state in states:
        value = signature(action, state)
        if value != result:
            alternatives[value] += state[3]
    wrong_value = alternatives.most_common(1)[0][0] if alternatives else result
    wrong_states = totals(state for state in states if signature(action, state) == wrong_value)
    wrong_models = read_learned(row, models, frozen, known, records, initial, wrong_states, action, wrong_value)
    replay, _ = take(db, tools, counts, row, action, "replay")
    assert replay == result and read_learned(row, models, frozen, known, records, initial, direct["full"], action, replay) == learned
    restored = totals(state for state in states if signature(action, state) == replay)
    assert predict(restored, row["queries"]) == forecasts["full"]
    return {**row, "afterThird": {name: observed[option] for name, option in actions.items()},
            "forecasts": {**forecasts, **learned}, "distinctThirdCalls": len(observed),
            "changedOnCorrection": {"full": predict(wrong_states, row["queries"]) != forecasts["full"],
                                    **{name: wrong_models[name] != estimates for name, estimates in learned.items()}}}


def run(release):
    torch.set_num_threads(1)
    cases = worlds(106000, "rtm/507/executed-role-provenance")
    counts = Counter()
    models, metadata = restore(MODELS)
    with TemporaryDirectory(prefix="rtm-role-provenance-") as directory:
        root = Path(directory)
        for name in ("training.json", "pairs.safetensors", "events.safetensors"):
            (root / name).symlink_to(MODELS / f"rtm-transfer-474-{name}")
        earlier, _ = restore_training(root, FROZEN, ARCHITECTURES)
        database = root / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install(db, cases, track_roles=True)
            with (http_tool(partial(resolve, database), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                initial = [capture(tools, counts, world) for world in cases]
                for row, *_ in initial:
                    row["first"] = f"trace/{row['target']}"
                sealed_first = seal([row for row, *_ in initial])
                second_plans = [plan(db, tools, counts, item) for item in initial]
                sealed_second = seal([row for row, *_ in second_plans])
                second = [observe_followup(db, tools, counts, {}, item) for item in second_plans]
                third = [plan_third(item) for item in second]
                sealed_third = seal([row for row, *_ in third])
                rows = [finish(db, tools, counts, models, earlier["pairs"], item) for item in third]
                sealed_forecasts = seal(rows)
                for row in rows:
                    world, target = row["world"], row["target"]
                    row["labels"] = [capture_native(tools, counts, world, *divmod(point, 4), 1, f"held-{world}-{point}")[0]
                                     for point in row["queries"]]
                    row["semantics"], links = cases[world]
                    row["connection"] = f"target-{links[target - 2]}-witness-{links[row['witness'] - 2]}"
                    row["parser"] = "ipaddress" if alternate(world) else "csv"
                    row["transport"] = TRANSPORTS[(world + target) % 2]
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + row["distinctThirdCalls"] + 3 for row in rows)
    return {"run": 507, "releaseCommit": release, "weightSha256": metadata["weightSha256"], "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "physicalTransportCalls": counts,
            "initialCommitment": sealed_first, "secondPlanCommitment": sealed_second, "thirdPlanCommitment": sealed_third,
            "forecastCommitment": sealed_forecasts, "summary": report(rows, candidate="full", controls=("ordinary", "single")), "rows": rows}


def audit(artifact):
    assert artifact["run"] == 507
    rows = artifact["rows"]
    after_holdout = {"labels", "connection", "transport", "parser", "semantics"}
    after_third = {"afterThird", "forecasts", "changedOnCorrection", "distinctThirdCalls"}
    after_second = after_third | {"afterSecond", "afterSecondPlan"}
    unsealed = {"initialCommitment": after_second | {"afterFirst"}, "secondPlanCommitment": after_second,
                "thirdPlanCommitment": after_third, "forecastCommitment": set()}
    for key, later in unsealed.items():
        assert seal([{field: value for field, value in row.items() if field not in after_holdout | later} for row in rows]) == artifact[key]
    counts = Counter()
    for row in rows:
        world, target = row["world"], row["target"]
        scope = row["afterFirst"]
        expected = payload(world, target, 0, 0, f"trace-role-first-{world}")
        rejected, store = checked(scope["receipt"], expected)
        assert rejected == 0 and scope["attached"] == int(store == row["sourceStore"])
        second = scope["following"]
        choices = row["approvedNative"]
        assert second in choices and not set(choices).intersection(row["queries"])
        kinds = [record["descriptor"][:4].index(1) for record in row["initialRecords"]]
        kinds.extend([target, second // 4, *(point // 4 for point in row["queries"])])
        called = {}
        for name in ("ordinary", "single", "full"):
            mode, requested = row["afterSecondPlan"][name]
            observed, receipt = row["afterThird"][name]
            action = (mode, requested)
            kind = requested // 4 if mode == "native" else target
            if mode == "native":
                assert requested in choices and requested != second and observed in (0, 1) and not receipt
            else:
                assert scope["attached"] and mode == "role"
                key = called.get(action, name)
                diagnostic = {**payload(world, target, 3, 0, f"trace-role-read-{key}-{world}"), "read_roles": requested}
                rejected, origin = checked(receipt, diagnostic)
                axis_order = [0, 1, 2] if requested == "all" else [requested]
                assert rejected == 0 and origin == store and [axis for axis, _ in receipt["executed_roles"]] == axis_order
                assert observed == [source for _, source in receipt["executed_roles"]]
            if action not in called:
                kinds.append(kind)
            if name == "full":
                kinds.append(kind)
            called.setdefault(action, name)
        if scope["attached"]:
            single_axis = row["afterSecondPlan"]["single"][1]
            assert row["afterThird"]["single"][0] == [row["afterThird"]["full"][0][single_axis]]
        else:
            assert len(called) == 1
        assert len(called) == row["distinctThirdCalls"]
        counts.update(TRANSPORTS[(world + kind) % 2] for kind in kinds)
    assert counts == artifact["physicalTransportCalls"] and sum(len(row["labels"]) for row in rows) == artifact["heldRequests"]
    other_profiles = []
    for row in rows:
        indices = [index for index, point in enumerate(row["queries"]) if point % 4 != 3]
        assert indices
        other_profiles.append({**row, "labels": [row["labels"][i] for i in indices], "forecasts": {
            name: [forecast[i] for i in indices] for name, forecast in row["forecasts"].items()}})
    return {"verifiedWorlds": len(rows), "verifiedHeldRequests": artifact["heldRequests"], "physicalTransportCalls": counts,
            "otherProfiles": {"heldRequests": sum(len(row["labels"]) for row in other_profiles),
                              **report(other_profiles, candidate="full", controls=("ordinary", "single"))}}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2])), name="Executed role lineage diagnostic", structured=True, payload_model=RolePayload)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit")
        parser.add_argument("--audit", type=Path)
        args = parser.parse_args()
        if bool(args.audit) == bool(args.release_commit):
            parser.error("Choose a release commit to run the trial or a result file to audit.")
        result = audit(json.loads(args.audit.read_text())) if args.audit else run(args.release_commit)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
