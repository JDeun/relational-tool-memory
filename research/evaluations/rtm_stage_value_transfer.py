"""Read actual pre/post stage values with the same held policy and tool-call budget."""

import argparse
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_executed_route_provider import alternate, checked, install, payload
from rtm_executed_route_transfer import (
    branch,
    calibrate_stages,
    capture_native,
    direct_states,
    run_action,
)
from rtm_learned_competing_readout import FROZEN
from rtm_learned_source_acquisition import HistoricalPolicies, seal
from rtm_partial_source_transfer import ARCHITECTURES, partial_world
from rtm_sparse_policy_transfer import DEVELOPMENT, restore_training
from rtm_stage_operation_transfer import (
    CALIBRATION,
    MODELS,
    TRANSFORM,
    choose,
    held_worlds,
    learned,
    pool,
    predictions,
    prepare,
    report,
    resolve,
)
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS

from rtm_service.versioned_execution import ToolProtocolError


def validate_transitions(receipt, mapping):
    steps, transitions = receipt["executed_steps"], receipt.get("executed_transitions")
    if not isinstance(transitions, list):
        raise ToolProtocolError("Expected the completed stage transitions.")
    applied, values = [], []
    for transition in transitions:
        if not isinstance(transition, list) or len(transition) != 3:
            raise ToolProtocolError("Expected a stage and its before and after values.")
        step, before, after = transition
        if (not isinstance(step, str) or step not in mapping or step in applied
                or type(before) is not int or type(after) is not int or before not in (0, 1) or after not in (0, 1)
                or (values and values[-1][1] != before)):
            raise ToolProtocolError("Could not validate a distinct, continuous stage transition.")
        applied.append(step)
        values.append((before, after))
    axes = [mapping[step] for step in applied]
    if sorted(applied) != steps or axes != sorted(axes):
        raise ToolProtocolError("The transition sequence does not match the executed stages.")
    return values


def matches_values(kind, bits, *, target, observed, family):
    if kind != target:
        return True
    current = bits[3]
    for before, after in observed:
        expected = 1 - current if family == "flip" else int(family == "restrict")
        if (current, expected) != (before, after):
            return False
        current = expected
    return True


def plan(db, tools, counts, calibration, item):
    row, families, visible, records = item
    action = row["first"]["trace"]
    step, receipt = run_action(db, tools, counts, row, action, f"initial-stage-{row['world']}", calibration)
    masked = pool({name: branch(states, action, step) for name, states in families.items()})
    follow = choose(masked, row["approvedNative"], row["queries"])
    values = validate_transitions(receipt, calibration[str(int(alternate(row["world"])))])
    return {**row, "afterFirst": {"receipt": receipt, "step": step, "following": follow}}, masked, values, visible, records


def assess(db, tools, counts, calibration, history, models, item):
    row, masked, values, visible, records = item
    stage, action = row["afterFirst"]["step"], row["afterFirst"]["following"]
    filters, detailed = None, masked
    if values:
        filters = {name: partial(matches_values, target=row["target"], observed=values, family=name) for name in TRANSFORM}
        candidates = {name: branch(direct_states(history, visible, retain_axes=True, transform=transform, nominal_filter=filters[name]),
                                   row["first"]["trace"], stage) for name, transform in TRANSFORM.items()}
        detailed = pool(candidates)
        assert detailed
    result, _ = run_action(db, tools, counts, row, action, f"follow-{row['world']}", calibration)
    queries = row["queries"]

    def evaluate(value):
        memories = learned(models, row, visible, records, action, value, nominal_filters=filters)
        return {"masked": predictions(branch(masked, action, value), queries),
                "detailed": predictions(branch(detailed, action, value), queries), **memories}

    estimates = evaluate(result)
    wrong = evaluate(1 - result)
    replay, _ = run_action(db, tools, counts, row, action, f"replay-{row['world']}", calibration)
    assert replay == result and evaluate(replay) == estimates
    changed = {name: wrong[name] != estimates[name] for name in estimates}
    return {**row, "afterSecond": result, "forecasts": estimates, "changedOnCorrection": changed}


def run(release):
    torch.set_num_threads(1)
    worlds = held_worlds(99080, "rtm/499/actual-stage-transitions")
    counts = Counter()
    history = HistoricalPolicies([partial_world("development", number) for number in range(DEVELOPMENT)])
    with TemporaryDirectory(prefix="rtm-stage-values-") as directory:
        root = Path(directory)
        for name in ("training.json", "pairs.safetensors", "events.safetensors"):
            (root / name).symlink_to(MODELS / f"rtm-transfer-474-{name}")
        models, training = restore_training(root, FROZEN, ARCHITECTURES)
        database = root / "policies.sqlite"
        with closing(sqlite3.connect(database)) as db:
            install(db, {**{number: links for number, (_, links) in worlds.items()}, **dict.fromkeys(CALIBRATION, (1, 1))})
            db.execute("CREATE TABLE semantics (world INTEGER PRIMARY KEY, forced_strict INTEGER)")
            forced = {"flip": None, "restrict": 1, "permit": 0}
            policies = {number: forced[name] for number, (name, _) in worlds.items()}
            policies.update(dict.fromkeys(CALIBRATION))
            db.executemany("INSERT INTO semantics VALUES (?, ?)", policies.items())
            db.commit()
            with (http_tool(partial(resolve, database, stage_details=True), published=API, endpoint=ROUTE, structured=True) as http,
                  mcp_tool(__file__, arguments=(str(database),), structured=True) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                calibration = calibrate_stages(db, tools, CALIBRATION)
                prepared = [prepare(tools, counts, history, number) for number in worlds]
                for row, *_ in prepared:
                    row["first"].pop("ordinary")
                initial_commitment = seal([item[0] for item in prepared])
                planned = [plan(db, tools, counts, calibration, item) for item in prepared]
                plan_commitment = seal([item[0] for item in planned])
                rows = [assess(db, tools, counts, calibration, history, models, item) for item in planned]
                forecast_commitment = seal(rows)
                for row in rows:
                    number, target = row["world"], row["target"]
                    row["labels"] = [capture_native(tools, counts, number, *divmod(point, 4), 1, f"holdout-{number}-{point}")[0]
                                     for point in row["queries"]]
                    row["semantics"], links = worlds[number]
                    row["connection"] = f"target-{links[target - 2]}-witness-{links[row['witness'] - 2]}"
                    row["parser"] = f"backend-{int(alternate(number))}"
                    row["transport"] = TRANSPORTS[(number + target) % 2]
    assert sum(counts.values()) == sum(len(row["initialRecords"]) + len(row["labels"]) + 3 for row in rows)
    return {"run": 499, "releaseCommit": release, "weightSha256": training["weightSha256"], "stageCalibration": calibration,
            "calibrationCalls": 4 * len(CALIBRATION), "worlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "physicalTransportCalls": counts, "initialCommitment": initial_commitment, "planCommitment": plan_commitment,
            "forecastCommitment": forecast_commitment, "summary": report(rows, candidate="detailed", controls=("masked",)), "rows": rows}


def audit(artifact):
    assert artifact["run"] == 499
    rows = artifact["rows"]
    excluded = {"labels", "connection", "transport", "semantics", "parser"}
    later = {"afterSecond", "forecasts", "changedOnCorrection"}
    for name, unsealed in (("initialCommitment", later | {"afterFirst"}), ("planCommitment", later), ("forecastCommitment", set())):
        assert seal([{key: value for key, value in row.items() if key not in excluded | unsealed} for row in rows]) == artifact[name]
    other_profiles = []
    counts = Counter()
    for row in rows:
        world, target = row["world"], row["target"]
        result = row["afterFirst"]
        receipt = result["receipt"]
        expected = payload(world, target, 3, 0, f"trace-steps-initial-stage-{world}")
        rejected, origin = checked(receipt, expected)
        mapping = artifact["stageCalibration"][str(int(alternate(world)))]
        values = validate_transitions(receipt, mapping)
        axes = sorted(mapping[step] for step in receipt["executed_steps"])
        assert rejected == 0 and result["step"] == [int(origin == row["sourceStore"]), axes]
        assert values or row["forecasts"]["masked"] == row["forecasts"]["detailed"]
        assert result["following"] in row["approvedNative"] and not set(row["approvedNative"]).intersection(row["queries"])
        kinds = [record["descriptor"][:4].index(1) for record in row["initialRecords"]]
        kinds.extend([target, result["following"] // 4, result["following"] // 4, *(point // 4 for point in row["queries"])])
        counts.update(TRANSPORTS[(world + kind) % 2] for kind in kinds)
        included = [i for i, point in enumerate(row["queries"]) if point % 4 != 3]
        assert included
        other_profiles.append({**row, "labels": [row["labels"][i] for i in included], "forecasts": {
            name: [values[i] for i in included] for name, values in row["forecasts"].items()}})
    assert counts == artifact["physicalTransportCalls"] and sum(len(row["labels"]) for row in rows) == artifact["heldRequests"]
    assert report(rows, candidate="detailed", controls=("masked",)) == artifact["summary"]
    return {"verifiedHeldRequests": artifact["heldRequests"], "otherProfiles": {"heldRequests": sum(len(row["labels"]) for row in other_profiles),
            **report(other_profiles, candidate="detailed", controls=("masked",))}}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2]), stage_details=True), name="Executed stage states", structured=True)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit")
        parser.add_argument("--audit", type=Path)
        args = parser.parse_args()
        if bool(args.audit) == bool(args.release_commit):
            parser.error("Choose a release commit to run the trial or a result file to audit.")
        result = audit(json.loads(args.audit.read_text())) if args.audit else run(args.release_commit)
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
