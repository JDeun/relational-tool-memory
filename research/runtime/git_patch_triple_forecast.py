import argparse
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory

from archive_triple_forecast import CELLS, canonical, conditional, pair_only


SNAPSHOT = "6e921aab7384267492073786f8c895c5d878813f"
LAGS = (1, 8)
HISTORY, HELD = 96, 96
REPAIRS = range(0, HISTORY, 8)
CAP = 180
PATHS = (":(glob)**/*.md", ":(glob)**/*.mjs", ":(glob)**/*.py")
CHECKS = (("--ignore-space-change",), ("-C1",), ())


def git(root, env, *arguments, data=None, accepted=(0,)):
    result = subprocess.run(["git", "-C", str(root), *arguments], env=env, input=data,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
    if result.returncode not in accepted:
        raise RuntimeError(f"git {arguments[0]} exited {result.returncode}: {result.stderr.decode(errors='replace')[:600]}")
    return result


def manifest(root, env, *, offset=0, limit=HISTORY + HELD):
    history = git(root, env, "log", "--no-merges", "--format=%ct %H %P", SNAPSHOT).stdout.decode().splitlines()
    candidates = sorted((int(time), oid, parents[0]) for time, oid, *parents in (row.split() for row in history) if parents)
    selected = []
    skipped = 0
    for timestamp, oid, parent in candidates:
        older = git(root, env, "rev-parse", "--verify", f"{parent}~{max(LAGS)}", accepted=(0, 128))
        if older.returncode:
            continue
        data = git(root, env, "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames", "--diff-filter=M",
                   "--src-prefix=a/", "--dst-prefix=b/", "--unified=3", parent, oid, "--", *PATHS).stdout
        if not 0 < len(data) <= 262_144:
            continue
        if skipped < offset:
            skipped += 1
            continue
        bases = [git(root, env, "rev-parse", "--verify", f"{parent}~{LAGS[0]}").stdout.decode().strip(),
                 older.stdout.decode().strip()]
        selected.append(({"timestamp": timestamp, "patchCommit": oid, "parent": parent, "bytes": len(data),
                          "patchSha256": sha256(data).hexdigest(), "bases": bases}, data))
        if len(selected) == limit:
            break
    assert len(selected) == limit, f"only {len(selected)} eligible patches"
    return selected


def observe(root, *, offset=0, limit=HISTORY + HELD, repair_indices=REPAIRS):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
    selected = manifest(root, env, offset=offset, limit=limit)
    rows = []
    with TemporaryDirectory(prefix="rtm-patch-check-") as scratch:
        index = Path(scratch) / "index"
        env["GIT_INDEX_FILE"] = str(index)

        def inspect(data, fields):
            original = index.read_bytes()
            result = git(root, env, "-c", "apply.ignoreWhitespace=no", "apply", "--cached", "--check", "--whitespace=nowarn",
                         *fields, "-", data=data, accepted=(0, 1))
            assert index.read_bytes() == original, "patch check changed the temporary index"
            return result.returncode

        for index_in_history, (entry, data) in enumerate(selected):
            for lag, tree in zip(LAGS, entry["bases"], strict=True):
                git(root, env, "read-tree", "--reset", tree)
                bits = [inspect(data, fields) for fields in CHECKS]
                rows.append({"index": index_in_history, "lag": lag, "bits": bits})
        repairs = []
        for patch_index in repair_indices:
            entry, data = selected[patch_index]
            for lag, tree in zip(LAGS, entry["bases"], strict=True):
                git(root, env, "read-tree", "--reset", tree)
                repairs.append({"index": patch_index, "lag": lag, "reread": inspect(data, CHECKS[2])})
    version = git(root, env, "--version").stdout.decode().strip()
    return {"git": version, "patches": [entry for entry, _ in selected], "rows": rows, "repairs": repairs}


def verify_transcript(report, patch_count):
    patches, rows = (report[key] for key in ("patches", "rows"))
    assert report["snapshot"] == SNAPSHOT and len(patches) == patch_count
    order = [(entry["timestamp"], entry["patchCommit"]) for entry in patches]
    assert order == sorted(order) and len(set(order)) == len(order)
    for entry in patches:
        assert len(bytes.fromhex(entry["patchSha256"])) == 32 and 0 < entry["bytes"] <= 262_144
        assert len(entry["bases"]) == len(LAGS)
        assert all(len(bytes.fromhex(oid)) == 20 for oid in [entry["patchCommit"], entry["parent"], *entry["bases"]])
    assert [(entry["index"], entry["lag"]) for entry in rows] == [(i, lag) for i in range(patch_count) for lag in LAGS]
    assert all(tuple(row["bits"]) in CELLS for row in rows)


def lesson(report, *, include_trace=False):
    verify_transcript(report, HISTORY + HELD)
    rows, repairs = (report[key] for key in ("rows", "repairs"))
    assert [(entry["index"], entry["lag"]) for entry in repairs] == [(i, lag) for i in REPAIRS for lag in LAGS]
    cases, tests = [], []
    for lag in LAGS:
        observed = [tuple(row["bits"]) for row in rows if row["lag"] == lag]
        history, held = observed[:HISTORY], observed[HISTORY:]
        corrected = [(entry["index"], entry["reread"]) for entry in repairs if entry["lag"] == lag]
        assert all(history[i][2] == result for i, result in corrected)
        cases.append({"tool": f"git-lag-{lag}", "observations": history, "corrections": corrected})
        tests.append(held)
    script = Path(__file__).resolve().parents[1] / "reference" / "m4-archive-triple-revision.mjs"
    options = ["--patch-history", "--trace"] if include_trace else ["--patch-history"]
    audits = json.loads(subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(script), *options],
                                               input=canonical(cases), timeout=10))
    groups = []
    for lag, case, audit, held in zip(LAGS, cases, audits, tests, strict=True):
        baseline = [case["observations"].count(cell) for cell in CELLS]
        assert baseline == audit["baseline"] == audit["restored"] and case["tool"] == audit["tool"]
        smoothed = [count + 0.5 for count in baseline]
        fit, iterations, error = pair_only(smoothed)
        predictions = {"triple": conditional(smoothed), "pair": conditional(fit)}
        brier = {name: fsum((p[a * 2 + b] - c)**2 for a, b, c in held) / HELD for name, p in predictions.items()}
        restored = conditional([count + 0.5 for count in audit["restored"]])
        assert predictions["triple"] == restored
        gain = brier["pair"] - brier["triple"]
        support = [held.count(cell) for cell in CELLS]
        groups.append({**audit, "lag": lag, "heldCounts": support, "uniqueHeldContexts": len({row[:2] for row in held}),
                       "heldStrictFailures": sum(row[2] for row in held), "forecasts": predictions, "brier": brier,
                       "pairIterations": iterations, "pairMarginError": error, "tripleImprovement": gain, "keep": gain >= 0.005})
    calls = len(rows) * len(CHECKS) + len(repairs)
    assert calls == 1176
    return {"physicalCalls": calls, "groups": groups, "keep": all(group["keep"] for group in groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    signal.alarm(CAP)
    if args.verify:
        artifact = json.loads(args.verify.read_bytes())
        assert artifact["run"] == "175" and artifact["scores"] == lesson(artifact)
        replica = artifact["replication"]
        assert replica["platform"] == "Linux aarch64 (GB10)" and replica["git"] != artifact["git"]
        evidence = {key: artifact[key] for key in ("patches", "rows", "repairs", "scores")}
        assert replica["artifactDigest"] == sha256(canonical(evidence)).hexdigest()
    else:
        project = Path(__file__).resolve().parents[2]
        record = {"run": "175", "snapshot": SNAPSHOT, **observe(project)}
        print(json.dumps({**record, "scores": lesson(record)}, indent=2))
