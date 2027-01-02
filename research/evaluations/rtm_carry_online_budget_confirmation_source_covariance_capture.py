"""R5762. Read public workflow metadata over ten complete UTC days."""

import json
import re
import subprocess

import rtm_carry_online_budget_confirmation_source_ci_capture as ci

FIELDS = ci.FIELDS
WORKFLOWS = {"uv": "ci.yml", "ruff": "ci.yaml"}
WINDOWS = {
    "calibration": ("2026-12-01T00:00:00Z", "2026-12-03T23:59:59Z"),
    "evaluation": ("2026-12-04T00:00:00Z", "2026-12-10T23:59:59Z"),
}


def _workflow(repo):
    if not isinstance(repo, str) or repo not in WORKFLOWS:
        raise ValueError("Expected uv or ruff")
    return WORKFLOWS[repo]


def _check(row, begin, end):
    if not isinstance(row, dict) or row.keys() != set(FIELDS):
        raise ValueError("Unexpected workflow metadata fields")
    if any(type(row[k]) is not int or row[k] <= 0 for k in ("id", "run_attempt")):
        raise ValueError("Invalid workflow ID or attempt")
    if not isinstance(row["head_sha"], str) or not re.fullmatch(
        r"[0-9a-f]{40}", row["head_sha"]
    ):
        raise ValueError("Invalid commit SHA")
    for key in ("event", "status", "conclusion"):
        value = row[key]
        if key == "conclusion" and value is None:
            continue
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", value):
            raise ValueError("Invalid workflow event, status or conclusion")
    if (row["status"] == "completed") != (row["conclusion"] is not None):
        raise ValueError("Workflow status and conclusion disagree")
    created, updated = (
        ci._timestamp(row["created_at"]),
        ci._timestamp(row["updated_at"]),
    )
    if not begin <= created <= end or updated < created:
        raise ValueError("Invalid workflow chronology")


def validate(repo, rows):
    """Check projected metadata. Repository and path are checked before projection."""
    _workflow(repo)
    if not isinstance(rows, list):
        raise TypeError("Expected workflow metadata list")
    seen = set()
    previous = None
    for row in rows:
        _check(row, WINDOWS["calibration"][0], WINDOWS["evaluation"][1])
        if row["id"] in seen or (previous is not None and ci._key(row) <= previous):
            raise ValueError("Duplicate or unsorted workflow runs")
        seen.add(row["id"])
        previous = ci._key(row)
    return rows


def _page(repo, begin, end, page):
    workflow = _workflow(repo)
    created = f"{begin}..{end}".replace(":", "%3A")
    endpoint = (
        f"repos/astral-sh/{repo}/actions/workflows/{workflow}/runs"
        f"?created={created}&per_page=100&page={page}"
    )
    result = subprocess.run(
        ["gh", "api", endpoint, "--hostname", "github.com"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )
    if result.returncode:
        raise RuntimeError("Workflow metadata request failed")
    try:
        data = json.loads(result.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("Invalid workflow response encoding") from None
    if (
        not isinstance(data, dict)
        or type(data.get("total_count")) is not int
        or data["total_count"] < 0
        or not isinstance(data.get("workflow_runs"), list)
    ):
        raise ValueError("Invalid page or daily count exceeds search limit")
    if data["total_count"] > 1000:
        raise SearchLimit(data["total_count"])
    rows = []
    for run in data["workflow_runs"]:
        if (
            not isinstance(run, dict)
            or not set(FIELDS).issubset(run)
            or run.get("path") != f".github/workflows/{workflow}"
            or not isinstance(run.get("repository"), dict)
            or run["repository"].get("full_name") != f"astral-sh/{repo}"
            or run["repository"].get("private", False) is not False
        ):
            raise ValueError("Unexpected workflow or repository metadata")
        row = {key: run[key] for key in FIELDS}
        _check(row, begin, end)
        rows.append(row)
    return data["total_count"], rows


class SearchLimit(ValueError):
    def __init__(self, count):
        super().__init__("Over the workflow search limit")
        self.count = count


def _complete(repo, begin, end):
    total = None
    result = []
    while total is None or len(result) < total:
        reported, batch = _page(repo, begin, end, len(result) // 100 + 1)
        if total is None:
            total = reported
        if reported != total or len(batch) != min(100, total - len(result)):
            raise ValueError("Inconsistent workflow total or incomplete page")
        result.extend(batch)
    return result


def _day(repo, date):
    try:
        return _complete(repo, f"{date}T00:00:00Z", f"{date}T23:59:59Z")
    except SearchLimit as exc:
        if repo != "ruff":
            raise
        expected = exc.count
    # R5762a. The repeated intervals are disjoint at UTC second precision.
    daily = []
    for h in range(0, 24, 6):
        daily.extend(
            _complete(repo, f"{date}T{h:02d}:00:00Z", f"{date}T{h + 5:02d}:59:59Z")
        )
    if len(daily) != expected:
        raise ValueError("Subdaily requests did not match the original daily total")
    return daily


def capture(repo):
    """Reconcile requested counts and unique IDs before returning any records."""
    _workflow(repo)
    rows = []
    for day in range(1, 11):
        rows.extend(_day(repo, f"2026-12-{day:02d}"))
    return validate(repo, sorted(rows, key=ci._key))
