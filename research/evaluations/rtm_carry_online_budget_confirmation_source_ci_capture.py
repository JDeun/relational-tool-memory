"""Capture a fixed window of public research-contract run metadata."""

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

REPO = "JDeun/relational-tool-memory"
WORKFLOW = "research-contract.yml"
WINDOWS = {
    "train": ("2026-12-14T21:00:00Z", "2026-12-16T23:59:59Z"),
    "validation": ("2026-12-17T00:00:00Z", "2026-12-17T23:59:59Z"),
    "test": ("2026-12-18T00:00:00Z", "2026-12-20T06:00:00Z"),
}
FIELDS = (
    "id",
    "head_sha",
    "event",
    "status",
    "conclusion",
    "run_attempt",
    "created_at",
    "updated_at",
)
_STATUSES = ("completed", "in_progress", "queued", "requested", "waiting", "pending")
_CONCLUSIONS = (
    "success",
    "failure",
    "neutral",
    "cancelled",
    "skipped",
    "timed_out",
    "action_required",
    "stale",
    "startup_failure",
)


def _timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value
    ):
        raise ValueError("Expected a UTC timestamp with second resolution")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z")
    except ValueError:
        raise ValueError("Invalid UTC date or time") from None
    return value


def _key(row):
    return row["created_at"], row["id"]


def _check(row, begin, end):
    if not isinstance(row, dict) or row.keys() != set(FIELDS):
        raise ValueError("Unexpected archived metadata fields")
    if any(type(row[k]) is not int or row[k] <= 0 for k in ("id", "run_attempt")):
        raise ValueError("Invalid run ID or attempt")
    if not isinstance(row["head_sha"], str) or not re.fullmatch(
        r"[0-9a-f]{40}", row["head_sha"]
    ):
        raise ValueError("Invalid commit identifier")
    if row["event"] not in ("push", "pull_request") or row["status"] not in _STATUSES:
        raise ValueError("Unexpected workflow event or status")
    if row["status"] == "completed":
        if row["conclusion"] not in _CONCLUSIONS:
            raise ValueError("Unexpected completed run conclusion")
    elif row["conclusion"] is not None:
        raise ValueError("Nonterminal run has a conclusion")
    created, updated = _timestamp(row["created_at"]), _timestamp(row["updated_at"])
    if not begin <= created <= end or updated < created:
        raise ValueError(
            "Run is outside the creation window or has reversed timestamps"
        )


def validate(name, rows):
    """Verify the projected chronological record, including rejected attempts."""
    if name not in WINDOWS or not isinstance(rows, list):
        raise ValueError("Expected a named window and a list of runs")
    seen = set()
    previous = None
    for row in rows:
        _check(row, *WINDOWS[name])
        if row["id"] in seen or (previous is not None and _key(row) <= previous):
            raise ValueError("Duplicate run or nonchronological metadata")
        seen.add(row["id"])
        previous = _key(row)
    return rows


def _page(begin, end, page):
    created = f"{begin}..{end}".replace(":", "%3A")
    endpoint = (
        f"repos/{REPO}/actions/workflows/{WORKFLOW}/runs"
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
        or not 0 <= data["total_count"] <= 1000
        or not isinstance(data.get("workflow_runs"), list)
    ):
        raise ValueError("Invalid workflow page or range exceeds the search limit")
    rows = []
    for run in data["workflow_runs"]:
        if (
            not isinstance(run, dict)
            or not set(FIELDS).issubset(run)
            or run.get("path") != f".github/workflows/{WORKFLOW}"
            or not isinstance(run.get("repository"), dict)
            or run["repository"].get("full_name") != REPO
        ):
            raise ValueError("Unexpected workflow or repository metadata")
        row = {k: run[k] for k in FIELDS}
        _check(row, begin, end)
        rows.append(row)
    return data["total_count"], rows


def capture(name):
    """Collect without filtering failures, retries or nonterminal runs."""
    if name not in WINDOWS:
        raise ValueError("Unknown capture window")
    begin, end = WINDOWS[name]
    windows = [(begin, end)]
    if name == "test":
        windows = [(begin, "2026-12-18T23:59:59Z"), ("2026-12-19T00:00:00Z", end)]
    rows = []
    for first, last in windows:
        total = None
        fetched = 0
        while total is None or fetched < total:
            reported, batch = _page(first, last, fetched // 100 + 1)
            if total is None:
                total = reported
            if total != reported or len(batch) != min(100, total - fetched):
                raise ValueError("Inconsistent workflow total or incomplete page")
            rows.extend(batch)
            fetched += len(batch)
    return validate(name, sorted(rows, key=_key))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=tuple(WINDOWS))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    if args.destination.exists():
        raise FileExistsError(args.destination)
    rows = capture(args.window)
    with args.destination.open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
