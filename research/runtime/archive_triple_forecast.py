import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import fsum
from pathlib import Path
import os
import subprocess
import tarfile
from time import monotonic
import zipfile

TOOLS = ("zip", "tar")
CELLS = tuple(product((0, 1), repeat=3))
CONTEXTS = tuple(product((0, 1), repeat=2))
PAIRS = ((0, 1), (0, 2), (1, 2))
HISTORY, HELD = 256, 512


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def archive(tool, split, index, *, run="168"):
    seed = sha256(f"rtm/{run}/{tool}/{split}/{index}".encode()).digest()
    version = 2 if seed[0] < 102 else 1
    identifier = seed[5:13].hex()
    amount = seed[4]
    digest = sha256(canonical({"id": identifier, "amount": amount})).hexdigest()
    body = canonical({"id": identifier, "amount": str(amount) if seed[1] < 97 else amount})
    if seed[2] < 90:
        body += b" "
    if seed[3] < 38:
        digest = ("1" if digest[0] == "0" else "0") + digest[1:]
    entries = {"manifest.json": canonical({"schema": version, "id": identifier, "sha256": digest}), "payload.json": body}
    output = BytesIO()
    if tool == "zip":
        with zipfile.ZipFile(output, "w") as handle:
            for name, data in entries.items():
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                handle.writestr(info, data)
    else:
        with tarfile.open(fileobj=output, mode="w") as handle:
            for name, data in entries.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                handle.addfile(info, BytesIO(data))
    return output.getvalue()


def inspect(tool, data, role):
    names = (("manifest.json",), ("payload.json",), ("manifest.json", "payload.json"))[role]
    stream = BytesIO(data)
    if tool == "zip":
        with zipfile.ZipFile(stream) as handle:
            contents = [handle.read(name) for name in names]
    else:
        with tarfile.open(fileobj=stream, mode="r:") as handle:
            contents = [handle.extractfile(name).read() for name in names]
    if role == 0:
        manifest = json.loads(contents[0])
        return int(set(manifest) != {"schema", "id", "sha256"} or manifest["schema"] != 1)
    if role == 1:
        payload = json.loads(contents[0])
        return int(type(payload["amount"]) is not int)
    manifest = json.loads(contents[0])
    raw = contents[1]
    payload = json.loads(raw)
    if manifest["schema"] == 2:
        raw = canonical({"id": payload["id"], "amount": int(payload["amount"])})
    return int(payload["id"] != manifest["id"] or sha256(raw).hexdigest() != manifest["sha256"])


def collect(tool, split, size, digest, *, run="168"):
    observed, calls = [], 0
    for index in range(size):
        data = archive(tool, split, index, run=run)
        outcomes = tuple(inspect(tool, data, role) for role in range(3))
        observed.append(outcomes)
        digest.update(sha256(data).digest() + bytes(outcomes))
        calls += 3
    return observed, calls


def pair_only(counts):
    total = fsum(counts)
    groups = [[tuple(i for i, cell in enumerate(CELLS) if (cell[a], cell[b]) == values)
               for values in CONTEXTS] for a, b in PAIRS]
    targets = [[fsum(counts[index] / total for index in group) for group in family] for family in groups]
    fit = [0.125] * len(CELLS)
    for iteration in range(1, 2001):
        for family, margins in zip(groups, targets, strict=True):
            for group, expected in zip(family, margins, strict=True):
                scale = expected / fsum(fit[index] for index in group)
                for index in group:
                    fit[index] *= scale
        error = max(abs(fsum(fit[index] for index in group) - expected)
                    for family, margins in zip(groups, targets, strict=True)
                    for group, expected in zip(family, margins, strict=True))
        if error <= 1e-12:
            return fit, iteration, error
    raise AssertionError("pair margins did not converge")


def conditional(values):
    return [values[i + 1] / (values[i] + values[i + 1]) for i in range(0, len(values), 2)]


def evaluate(*, run="168", include_trace=False):
    started = monotonic()
    digest = sha256()
    cases, heldouts, calls = [], [], 0
    for tool in TOOLS:
        history, history_calls = collect(tool, "history", HISTORY, digest, run=run)
        held, held_calls = collect(tool, "held", HELD, digest, run=run)
        corrected = [(i, inspect(tool, archive(tool, "history", i, run=run), 2)) for i in range(0, HISTORY, 16)]
        assert all(history[i][2] == outcome for i, outcome in corrected)
        digest.update(bytes(outcome for _, outcome in corrected))
        cases.append({"tool": tool, "observations": history, "corrections": corrected})
        heldouts.append(held)
        calls += history_calls + held_calls + len(corrected)
    assert calls == 4640
    verifier = Path(__file__).resolve().parents[1] / "reference" / "m4-archive-triple-revision.mjs"
    options = ["--trace"] if include_trace else []
    audits = json.loads(subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(verifier), *options],
                                               input=canonical(cases), timeout=10))
    groups = []
    for case, held, audit in zip(cases, heldouts, audits, strict=True):
        counts = [case["observations"].count(cell) for cell in CELLS]
        assert counts == audit["baseline"] == audit["restored"] and audit["tool"] == case["tool"]
        smoothed = [count + 0.5 for count in counts]
        fit, iterations, margin_error = pair_only(smoothed)
        forecasts = {"triple": conditional(smoothed), "pair": conditional(fit)}
        brier = {name: fsum((values[a * 2 + b] - c)**2 for a, b, c in held) / HELD
                 for name, values in forecasts.items()}
        held_counts = [held.count(cell) for cell in CELLS]
        improvement = brier["pair"] - brier["triple"]
        groups.append({**audit, "heldCounts": held_counts, "heldFailureRates": conditional(held_counts),
                       "forecasts": forecasts, "brier": brier, "tripleImprovement": improvement,
                       "pairIterations": iterations, "pairMarginError": margin_error, "keep": improvement >= 0.005})
    assert monotonic() - started <= 30
    return {"run": run, "historyPerTool": HISTORY, "heldPerTool": HELD, "physicalCalls": calls,
            "evidenceDigest": digest.hexdigest(), "groups": groups, "keep": all(group["keep"] for group in groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    report = evaluate()
    if args.verify:
        assert report == json.loads(args.verify.read_bytes())
    else:
        print(json.dumps(report, indent=2))
