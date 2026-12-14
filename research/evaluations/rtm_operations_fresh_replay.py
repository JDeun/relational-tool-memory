import argparse
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import signal
from statistics import mean
from subprocess import check_output
import sys
from time import monotonic

from rtm_service.model import QwenRuntime, result
from rtm_service.workflow import OperationalForecast
from operational_ci_forecast import as_time
from phase_relation_forecast import workflow_plan
from remaining_relation_forecast import remaining


REPO = "JDeun/relational-tool-memory"
FILE = ".github/workflows/research-contract.yml"
BEGIN = "2026-12-11T14:00:00Z"
END = "2026-12-14T03:20:00Z"
PARENTS = ("193-development", "193-cohort", "194-past", "194-holdout")


def api(path, *arguments):
    return json.loads(check_output(["gh", "api", path, *arguments], text=True, timeout=30))


def plan_at(commit):
    local = workflow_plan(commit)
    if local:
        return local
    from yaml import safe_load

    raw = b64decode(api(f"repos/{REPO}/contents/{FILE}?ref={commit}")["content"])
    steps = safe_load(raw)["jobs"]["pytorch-parity"]["steps"]
    return [step["name"] if "name" in step else "Run " + (step.get("uses") or step["run"]).splitlines()[0]
            for step in steps]


def capture(*, begin=BEGIN, end=END, excluded_runs=(), paginate=False):
    existing = {row["run"] for part in PARENTS for row in result(part)["runs"]}
    existing.update(excluded_runs)
    route = f"repos/{REPO}/actions/workflows/research-contract.yml/runs"
    lower = (datetime.fromisoformat(begin) - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    arguments = ("-X", "GET", "-f", "per_page=100", "-f", f"created={lower}..{end}")
    pages = api(route, *arguments, "--paginate", "--slurp") if paginate else [api(route, *arguments)]
    runs = [run for page in pages for run in page["workflow_runs"]]
    assert len({run["id"] for run in runs}) == len(runs) == pages[0]["total_count"], "Incomplete workflow listing."
    fresh = [run for run in runs if run["id"] not in existing and run["run_attempt"] == 1]
    probe = result(194)["scores"]["probe"]

    def projects(row):
        jobs = api(f"repos/{REPO}/actions/runs/{row['id']}/jobs", "-X", "GET", "-f", "per_page=100")["jobs"]
        found = [job for job in jobs if job["name"] == "pytorch-parity"]
        if len(found) != 1:
            return None, "missingJob"
        job = found[0]
        if not (job["started_at"] and job["completed_at"] and begin <= job["started_at"] < job["completed_at"] <= end):
            return None, "outsideTimeWindow"
        if job["status"] != "completed" or job["conclusion"] not in ("success", "failure", "timed_out"):
            return None, "notCompletedNormally"
        observed = [step for step in job["steps"] if step["name"] == probe and step["conclusion"] == "success"]
        if len(observed) != 1 or not observed[0]["started_at"] or not observed[0]["completed_at"]:
            return None, "unavailableProbe"
        step = observed[0]
        parameters = {"status": "in_progress", "as_of": step["completed_at"], "probe": probe,
                      "elapsed_seconds": as_time(step["completed_at"]) - as_time(job["started_at"]),
                      "probe_seconds": as_time(step["completed_at"]) - as_time(step["started_at"]),
                      "pull_request": row["event"] == "pull_request"}
        assert 0 <= parameters["probe_seconds"] <= parameters["elapsed_seconds"]
        return {"run": row["id"], "job": job["id"], "head": row["head_sha"], "event": row["event"],
                "end": job["completed_at"], "outcome": job["conclusion"], "start": job["started_at"], "forecast": parameters}, None

    with ThreadPoolExecutor(6) as pool:
        returned = list(pool.map(projects, fresh))
    selected = sorted((row for row, _ in returned if row), key=lambda row: (row["start"], row["job"]))
    commits = sorted({row["head"] for row in selected})
    with ThreadPoolExecutor(6) as pool:
        plans = dict(zip(commits, pool.map(plan_at, commits), strict=True))
    excluded = {}
    for _, reason in returned:
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
    return {"repository": REPO, "workflow": FILE, "begin": begin, "end": end, "eligibleWindowRuns": len(fresh),
            "plansAtCommit": plans, "probeObserved": len(selected), "excluded": excluded, "cases": selected}


def evaluate(checkpoint, path):
    signal.alarm(300)
    began = monotonic()
    raw = path.read_bytes()
    dataset = json.loads(raw)
    model = OperationalForecast(QwenRuntime(checkpoint))
    forecasted, omitted = [], []
    for row in dataset["cases"]:
        body = {**row["forecast"], "plan": dataset["plansAtCommit"][row["head"]]}
        if not body["plan"]:
            omitted.append({"job": row["job"], "reason": "unknown_plan"})
            continue
        reply = model(body)
        if reply["status"] != "predicted":
            omitted.append({"job": row["job"], "reason": reply["reason"]})
            continue
        history = sorted((record for record in model.history if record["end"] <= body["as_of"]),
                         key=lambda record: (record["end"], record["job"]))
        probe = body["probe"]
        evidence = {"plan": body["plan"], "observed": {probe: (body["as_of"], body["elapsed_seconds"])},
                    "actualPhases": {probe: body["probe_seconds"]}}
        direct, support = remaining(history, evidence, probe, model.weight)
        assert support == reply["supported_phases"] and body["as_of"] < row["end"]
        predicted = reply["total_seconds"]
        actual = as_time(row["end"]) - as_time(row["start"])
        forecasted.append({"run": row["run"], "job": row["job"], "head": row["head"], "event": row["event"],
                           "rtm": predicted, "direct": min(900, max(300, direct)),
                           "recent": mean(record["seconds"] for record in history[-12:]), "actual": actual})
        print(f"223: job {row['job']} scored", file=sys.stderr, flush=True)
    scores = {key: mean(abs(row[key] - row["actual"]) for row in forecasted) if forecasted else None
              for key in ("rtm", "direct", "recent")}
    passed = len(forecasted) >= 12 and scores["rtm"] <= scores["recent"] * 0.95 and scores["rtm"] - scores["direct"] < 5
    return {"run": 223, "seconds": monotonic() - began, "evidenceSha256": sha256(raw).hexdigest(), "captured": len(dataset["cases"]),
            "heldout": len(forecasted), "uniqueCommits": len({row["head"] for row in forecasted}), "maeSeconds": scores,
            "excludedAtCollection": dataset["excluded"], "abstentions": omitted, "forecasts": forecasted,
            "decision": "keep" if passed else "discard"}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--capture", action="store_true")
    action.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.checkpoint and not args.evidence:
        parser.error("--checkpoint requires --evidence")
    data = capture() if args.capture else evaluate(args.checkpoint, args.evidence)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
