"""Run the R527 sustained qualification on the actual comparison service."""

import argparse
import json
import secrets
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from rtm_atomic_stage_evidence import AtomicTrial
from rtm_batched_memory_comparison import audit
from rtm_binary_receipt_correction import baseline, conflict, correction, trial_client
from rtm_durable_learned_comparison import ABSTAINED, comparison, same_predictions
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import serve
from rtm_schema_stage_transitions import declare, providers
from rtm_schema_versioned_execution import initialize

from rtm_service.ledger import Ledger

SECONDS = 120
WORKERS = 8


def traffic(arms, reports, path):
    http, mcp = arms["http"], arms["mcp"]
    original = {name: arm.revision for name, arm in arms.items()}
    options = [(name, point) for name, report in reports.items() for point in report["predictions"]]
    started = monotonic()
    deadline = started + SECONDS

    def worker(offset):
        times, count = [], Counter()
        while (now := monotonic()) < deadline:
            name, index = options[offset % len(options)]
            offset += 1
            code, result = comparison(arms[name], index)
            times.append(monotonic() - now)
            revision = result["revision"]
            assert code == 200 and result["policy_version"] == arms[name].policy
            if name == "http" and revision == original[name] + 1:
                assert result["reference"] == result["learned"] == ABSTAINED
            else:
                assert revision in ((original[name], original[name] + 2) if name == "http" else (original[name],))
                assert result == {**reports[name]["predictions"][index], "revision": revision}
            count[(name, revision)] += 1
        return times, count

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        workers = [pool.submit(worker, offset) for offset in range(WORKERS)]
        sleep(15)
        reports["http"]["conflict"] = conflict(http, path, reports["http"])
        sleep(10)
        repaired = correction(http, mcp, reports["http"], reports["mcp"])
        measured = [job.result(timeout=SECONDS + 30) for job in workers]
    times = sorted(seconds for sample, _ in measured for seconds in sample)
    counts = sum((count for _, count in measured), Counter())
    p95 = times[(95 * len(times) + 99) // 100 - 1]
    conflicted = counts[("http", original["http"] + 1)]
    corrected = counts[("http", original["http"] + 2)]
    assert counts[("mcp", original["mcp"])] >= 32
    return {"seconds": SECONDS, "workers": WORKERS, "requests": len(times), "p95Seconds": p95,
            "maxSeconds": times[-1], "counts": {f"{name}/{revision}": count for (name, revision), count in counts.items()},
            "mismatches": 0, "errors": 0, "conflictAbstentions": conflicted, "correctedReads": corrected,
            "accepted": p95 <= .05 and min(conflicted, corrected) >= 32, "correction": repaired}


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-batch-sustained-") as folder:
        root = Path(folder)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, MATCHED_WIDTH_PROFILES)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database, manifest = root / "ledger.sqlite", root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        with providers(paths) as actual:
            cases = {name: declare(name, transport) for name, transport in actual.items()}
            for definition, _, _ in cases.values():
                definition.update(learned_memory_comparison=True, require_correction_receipts=True)
                definition["instrumentation"]["stage_diagnostics"]["atomic"] = True
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, client_factory=trial_client, startup_timeout=180) as (process, read, write):
                ledger = Ledger(database)
                arms = {name: AtomicTrial(read, write, actual[name], cases[name], ledger) for name in paths}
                reports = {name: baseline(arm) for name, arm in arms.items()}
                sustained = traffic(arms, reports, paths["http"])
                before = {name: ledger.get(name) for name in paths}
                process.kill()
                assert process.wait(timeout=20) < 0
            with serve(root, options, database, viewer, executor, client_factory=trial_client, startup_timeout=180) as (_, read, write):
                for name, arm in arms.items():
                    arm.reads, arm.writes = read, write
                    assert ledger.get(name) == before[name] and same_predictions(arm, reports[name]["predictions"])
        revisions = audit(database, common)
        assert revisions == {name: arm.revision for name, arm in arms.items()}
        return {"run": 527, "release": release, "load": sustained, "audit": revisions,
                "restoredAfterRestart": sum(len(report["predictions"]) for report in reports.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.weights.resolve(), args.release_commit), sort_keys=True, indent=2))
