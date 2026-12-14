"""Make and score a live public CI forecast without passing the job's outcome to inference."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output


REPO = "JDeun/relational-tool-memory"
WORKFLOW = ".github/workflows/research-contract.yml"
ROOT = Path(__file__).resolve().parents[1] / "results"


def api(path):
    return json.loads(check_output(("gh", "api", f"repos/{REPO}/{path}"), text=True, timeout=20))


def receipt(number):
    owner, repo = REPO.split("/")
    query = """query($owner:String!, $repo:String!, $number:Int!) {
      repository(owner:$owner, name:$repo) {
        pullRequest(number:$number) { body createdAt lastEditedAt }
      }
    }"""
    arguments = ("gh", "api", "graphql", "-f", f"query={query}", "-f", f"owner={owner}", "-f", f"repo={repo}",
                 "-F", f"number={number}")
    return json.loads(check_output(arguments, text=True, timeout=20))["data"]["repository"]["pullRequest"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def timestamp(value):
    return int(datetime.fromisoformat(value).timestamp())


def capture(run_id):
    from rtm_operations_fresh_replay import plan_at

    run = api(f"actions/runs/{run_id}")
    assert run["path"] == WORKFLOW and run["run_attempt"] == 1
    jobs = api(f"actions/runs/{run_id}/jobs?per_page=100")["jobs"]
    job, = (job for job in jobs if job["name"] == "pytorch-parity")
    probe = json.loads((ROOT / "rtm-autoresearch-194.json").read_bytes())["scores"]["probe"]
    observed, = (step for step in job["steps"] if step["name"] == probe)
    assert job["status"] == "in_progress" and job["completed_at"] is None, "Job forecast window closed."
    assert observed["conclusion"] == "success", "Approved measurement is still unavailable."
    assert job["started_at"] <= observed["started_at"] <= observed["completed_at"] <= now()
    forecast = {"status": job["status"], "as_of": observed["completed_at"], "plan": plan_at(run["head_sha"]),
                "probe": probe, "elapsed_seconds": timestamp(observed["completed_at"])-timestamp(job["started_at"]),
                "probe_seconds": timestamp(observed["completed_at"])-timestamp(observed["started_at"]),
                "pull_request": run["event"] == "pull_request"}
    assert forecast["plan"] and probe in forecast["plan"]
    return {"run": run_id, "job": job["id"], "head": run["head_sha"], "jobStart": job["started_at"],
            "observedAt": now(), "forecast": forecast}


def forecast(path, checkpoint):
    from remaining_relation_forecast import remaining
    from rtm_service.model import QwenRuntime
    from rtm_service.workflow import OperationalForecast

    raw = path.read_bytes()
    current = json.loads(raw)
    body = current["forecast"]
    assert current.keys() == {"run", "job", "head", "jobStart", "observedAt", "forecast"}
    model = OperationalForecast(QwenRuntime(checkpoint))
    reply = model(body)
    history = sorted((row for row in model.history if row["end"] <= body["as_of"]), key=lambda r: (r["end"], r["job"]))
    probe = body["probe"]
    evidence = {"plan": body["plan"], "observed": {probe: (body["as_of"], body["elapsed_seconds"])},
                "actualPhases": {probe: body["probe_seconds"]}}
    direct, support = remaining(history, evidence, probe, model.weight)
    assert support == reply["supported_phases"]
    return {"run": current["run"], "job": current["job"], "head": current["head"], "inputSha256": sha256(raw).hexdigest(),
            "forecastTime": now(), "rtm": reply["total_seconds"], "direct": min(900, max(300, direct)),
            "recent": mean(row["seconds"] for row in history[-12:]), "supportedPhases": support}


def score(input_path, prediction_path, pr_number):
    raw = input_path.read_bytes()
    observed = json.loads(raw)
    predicted = json.loads(prediction_path.read_bytes())
    assert predicted["inputSha256"] == sha256(raw).hexdigest()
    for name in ("run", "job", "head"):
        assert observed[name] == predicted[name]
    review = receipt(pr_number)
    job = api(f"actions/jobs/{observed['job']}")
    prediction_digest = sha256(prediction_path.read_bytes()).hexdigest()
    marker = f"live-prediction-sha256={prediction_digest}"
    assert review["body"].splitlines().count(marker) == 1
    assert job["run_id"] == observed["run"] and job["head_sha"] == observed["head"]
    assert job["status"] == "completed" and job["started_at"] == observed["jobStart"]
    content_time = review["lastEditedAt"] or review["createdAt"]
    created, registered, completed = map(datetime.fromisoformat, (review["createdAt"], content_time, job["completed_at"]))
    captured, forecast_at = map(datetime.fromisoformat, (observed["observedAt"], predicted["forecastTime"]))
    assert created <= registered < completed, "Prediction body is not demonstrably earlier than the outcome."
    assert captured <= forecast_at <= registered
    actual = timestamp(job["completed_at"])-timestamp(job["started_at"])
    return {"run": observed["run"], "job": observed["job"], "head": observed["head"], "actualSeconds": actual,
            "serverReceipt": {"pullRequest": pr_number, "createdAt": review["createdAt"],
                              "lastEditedAt": review["lastEditedAt"], "predictionSha256": prediction_digest},
            "jobCompletedAt": job["completed_at"], "conclusion": job["conclusion"], "approvedCustomerCases": 0,
            "absoluteErrors": {name: abs(predicted[name]-actual) for name in ("rtm", "direct", "recent")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture-run", type=int)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--score-receipt", type=int)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--prediction", type=Path)
    args = parser.parse_args()
    if not args.capture_run and args.input is None:
        parser.error("--input is required for inference and scoring")
    if args.score_receipt and args.prediction is None:
        parser.error("--score-receipt requires --prediction")
    if args.capture_run:
        report = capture(args.capture_run)
    elif args.checkpoint:
        report = forecast(args.input, args.checkpoint)
    else:
        report = score(args.input, args.prediction, args.score_receipt)
    print(json.dumps(report, indent=2, allow_nan=False))
