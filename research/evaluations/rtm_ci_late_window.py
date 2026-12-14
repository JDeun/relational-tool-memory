"""Replay the frozen CI predictor in a later contiguous window with full pagination."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rtm_ci_independent_window import END as BEGIN, direct_difference, exclude_previous
from rtm_ci_readiness import ROOT, metrics, passes
from rtm_operations_fresh_replay import capture, evaluate


END = "2026-12-14T21:00:00Z"


def collect():
    previous = json.loads((ROOT / "rtm-autoresearch-291-evidence.json").read_text())
    excluded = exclude_previous() | {row["run"] for row in previous["cases"]}
    full = capture(begin=BEGIN, end=END, excluded_runs=excluded, paginate=True)
    plans = {}
    references = {}
    for commit, plan in full.pop("plansAtCommit").items():
        fingerprint = sha256(json.dumps(plan, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
        plans[fingerprint], references[commit] = plan, fingerprint
    return {**full, "plans": plans, "planAtCommit": references}


def run(checkpoint, path):
    raw = path.read_bytes()
    data = json.loads(raw)
    assert (data["begin"], data["end"]) == (BEGIN, END)
    assert data["probeObserved"] == len(data["cases"])
    plans = data.pop("plans")
    links = data.pop("planAtCommit")
    for fingerprint, plan in plans.items():
        assert sha256(json.dumps(plan, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest() == fingerprint
    data["plansAtCommit"] = {commit: plans[key] for commit, key in links.items()}
    with TemporaryDirectory(prefix="rtm-ci-late-replay-") as directory:
        expanded = Path(directory) / "evidence.json"
        expanded.write_text(json.dumps(data))
        replay = evaluate(checkpoint, expanded)
    rows = replay["forecasts"]
    aggregate = metrics(rows)
    coverage = len(rows) / replay["captured"] if replay["captured"] else 0
    comparison = direct_difference(rows)
    practical = (comparison["bootstrap95Seconds"] is not None and comparison["bootstrap95Seconds"][1] <= -5
                 and aggregate["maeSeconds"]["direct"]-aggregate["maeSeconds"]["rtm"] >= 5)
    return {**replay, **aggregate, "run": 420, "evidenceSha256": sha256(raw).hexdigest(),
            "window": [BEGIN, END], "coverage": coverage, "directComparison": comparison,
            "byEvent": {event: metrics([row for row in rows if row["event"] == event])
                        for event in sorted({row["event"] for row in rows})},
            "practicalGainOverDirect": practical, "approvedCustomerCases": 0,
            "decision": "keep" if coverage >= 0.90 and passes(aggregate, 12, 6) else "discard"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.checkpoint and args.evidence is None:
        parser.error("--checkpoint requires --evidence")
    print(json.dumps(collect() if args.capture else run(args.checkpoint, args.evidence), indent=2, allow_nan=False))
