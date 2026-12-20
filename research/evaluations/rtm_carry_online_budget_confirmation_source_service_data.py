"""R5734/35. Capture and reconstruct only the public RTM service workflow."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_capture as ci
import rtm_carry_online_budget_confirmation_source_ci_train as train

WORKFLOW = "rtm-service.yml"
WINDOWS = {
    "calibration": ("2026-12-11T00:00:00Z", "2026-12-16T23:59:59Z"),
    "transfer": ("2026-12-17T00:00:00Z", "2026-12-20T06:00:00Z"),
}


def _validate(name, rows):
    if name not in WINDOWS or not isinstance(rows, list):
        raise ValueError("Expected a service window and run list")
    seen = set()
    previous = None
    for row in rows:
        ci._check(row, *WINDOWS[name])
        if row["id"] in seen or (previous is not None and ci._key(row) <= previous):
            raise ValueError("Duplicate or unsorted workflow runs")
        previous = ci._key(row)
        seen.add(row["id"])
    return rows


def _page(begin, end, page):
    # The previous collector hardcodes research-contract.yml. Keep that
    # collector immutable and validate both the service path and repository.
    created = f"{begin}..{end}".replace(":", "%3A")
    url = (
        f"repos/{ci.REPO}/actions/workflows/{WORKFLOW}/runs"
        f"?created={created}&per_page=100&page={page}"
    )
    result = subprocess.run(
        ["gh", "api", url, "--hostname", "github.com"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError("Service workflow metadata request failed")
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
        raise ValueError("Invalid page or range exceeds search limit")
    rows = []
    for run in data["workflow_runs"]:
        if (
            not isinstance(run, dict)
            or not set(ci.FIELDS).issubset(run)
            or run.get("path") != f".github/workflows/{WORKFLOW}"
            or not isinstance(run.get("repository"), dict)
            or run["repository"].get("full_name") != ci.REPO
        ):
            raise ValueError("Unexpected workflow run")
        row = {key: run[key] for key in ci.FIELDS}
        ci._check(row, begin, end)
        rows.append(row)
    return data["total_count"], rows


def capture(name):
    """Page by UTC day and retain all eight fields, including omitted runs."""
    if name not in WINDOWS:
        raise ValueError("Unknown workflow window")
    begin, end = map(datetime.fromisoformat, WINDOWS[name])
    rows = []
    second = timedelta(seconds=1)
    while begin <= end:
        last = min(end, begin + timedelta(days=1) - second)
        first, final = (v.strftime("%Y-%m-%dT%H:%M:%SZ") for v in (begin, last))
        total = None
        fetched = 0
        while total is None or fetched < total:
            reported, batch = _page(first, final, fetched // 100 + 1)
            if total is None:
                total = reported
            if total != reported or len(batch) != min(100, total - fetched):
                raise ValueError("Incomplete workflow page or inconsistent total")
            rows.extend(batch)
            fetched += len(batch)
        begin = last + second
    return _validate(name, sorted(rows, key=ci._key))


def read(name, path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unrecognized service metadata")
    return _validate(name, json.loads(data))


def materialize(name, rows, earlier, training=None):
    """Deduplicate only service commits and freeze scales at calibration."""
    _validate(name, rows)
    _validate("calibration", earlier)
    if name == "calibration" and (earlier or training is not None):
        raise ValueError("Cannot refit calibration")
    if name == "transfer" and training is None:
        raise ValueError("Missing frozen calibration")
    cut = train.seconds(WINDOWS[name][1])
    v, removed = train.construct(rows, earlier, excluded=set(), cut=cut)
    x = v["observations"]
    if name == "calibration":
        transformed = np.log1p(x[:, :12])
        loc, sd = transformed.mean(axis=0), transformed.std(axis=0)
        sd = np.where(sd == 0, 1, sd)
        limits = np.floor(np.quantile(v["duration"], [0.25, 0.5])).astype(int)
        if limits[1] <= limits[0]:
            raise ValueError("Tied horizons")
    else:
        if "head" in training and not set(training["head"]).issubset(
            {row["head_sha"] for row in earlier}
        ):
            raise ValueError("Incomplete calibration history")
        loc, sd, limits = (training[k] for k in ("location", "spread", "limits"))
    heads = set(v["head"])
    if len(heads) != len(x) or any(row["head_sha"] in heads for row in earlier):
        raise ValueError("Repeated service prediction target")
    v.update(
        location=loc,
        spread=sd,
        limits=limits,
        x=train.scale(x, loc, sd),
        y=train.encode(v["duration"], limits),
        recent=train.encode(x[:, :4], limits),
    )
    return v, {
        "total": len(rows),
        "included": len(x),
        "excluded": removed,
        "pr": int(v["pr"].sum()),
        "hours": len(np.unique(v["start"] // 3600)),
        "limitsSec": limits.tolist(),
        "classes": np.bincount(v["y"], minlength=3).tolist(),
    }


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
