import argparse
from hashlib import sha256
import json
from math import fsum, isfinite
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import monotonic

import torch

from qwen35_checkpoint import FILES, MODEL, REVISION
from qwen_joint_pair import parent_record
from qwen_joint_pair_cue import frozen_readout
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import (
    CAP, CONTEXTS, POINTS, QUESTIONS, STATES, addressed, fit_coefficients, pair_forecast,
)
from two_mode_factorized import verify_or_print


BASE = ((5, 4), (4, 3), (7, 6), (6, 5))
TOOLS = ("uint32", "json")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def decoder(tool, config, payload):
    if tool == "uint32":
        formats = (">I", "<I")
        word = int.from_bytes(bytes((0x75, payload[0], payload[1], 0xC8)), "big")
        encoded = struct.pack(formats[config], word)

        def failed(option):
            return int(struct.unpack(formats[option], encoded)[0] != word)
    else:
        encodings = ("utf-8", "utf-16-be")
        document = {"payload": payload.hex(), "kind": "결합"}
        encoded = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode(encodings[config])

        def failed(option):
            try:
                return int(json.loads(encoded.decode(encodings[option])) != document)
            except (UnicodeError, json.JSONDecodeError):
                return 1
    return failed


def observe():
    digest = sha256()
    cases, calls = [], 0
    for tool in TOOLS:
        for world in (0, 1):
            rows, saved = [], []
            for (a, b), (n0, n1) in zip(CONTEXTS, BASE, strict=True):
                sign = a ^ b ^ world
                bias = 2 if sign == 0 else -2
                outcomes = [0] * (n0 + bias) + [1] * (n1 - bias)
                for repeat, c in enumerate(outcomes):
                    observed = []
                    for role, expected in zip(("a", "b", "c"), (a, b, c), strict=True):
                        seed = sha256(f"rtm/158/{tool}/{world}/{a}/{b}/{repeat}/{role}".encode()).digest()
                        config = seed[0] & 1
                        decode = decoder(tool, config, seed[1:])
                        option = config ^ expected
                        actual = decode(option)
                        assert actual == expected
                        calls += 1
                        observed.append(actual)
                        digest.update(seed + bytes((0, option, actual)))
                        start = 0 if sign == 0 else n0 + bias
                        if role == "c" and start <= repeat < start + 4:
                            saved.append((len(rows), seed, option, decode))
                    rows.append(observed)
            edits = [(index, 1 - rows[index][2]) for index, *_ in saved]
            rereads = []
            for (index, seed, option, decode), (_, wrong) in zip(saved, edits, strict=True):
                repaired = decode(option)
                assert repaired == 1 - wrong
                calls += 1
                digest.update(seed + bytes((1, option, repaired)))
                rereads.append((index, repaired))
            cases.append({"tool": tool, "world": world, "observations": rows, "dirty": edits, "rereads": rereads})
    assert calls == 544
    script = Path(__file__).resolve().parents[1] / "reference" / "m4-joint-triple-transfer.mjs"
    raw = json.dumps({"evidenceDigest": digest.hexdigest(), "calls": calls, "cases": cases}).encode()
    verified = subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(script)], input=raw, timeout=25)
    return json.loads(verified)


def point_sets(evidence):
    points = [set(), set()]
    for row in evidence["rows"]:
        for index, (a, b) in enumerate(CONTEXTS):
            points[a].add((b, pair_forecast(row["baseline"]["pairs"], a, b)))
            points[a].update((b, row[state]["forecast"][index]) for state in STATES)
    return [sorted(values) for values in points]


def measure(checkpoint, weights, device, evidence):
    inputs = [[addressed(cue, p) for cue, p in points] for points in point_sets(evidence)]

    def evaluate(read, started):
        reports = []
        for question in QUESTIONS:
            values = [read(rows, question.replace("{a}", str(left))) for left, rows in enumerate(inputs)]
            reports.append({"oddsByLeft": values})
            print(f"158: {device.type} wording {len(reports)} completed at {monotonic() - started:.1f}s",
                  file=sys.stderr, flush=True)
        return reports

    return frozen_readout(checkpoint, weights, device, CAP[device.type], evaluate)


def score(record, evidence, calibration_artifact):
    assert (record["model"], record["revision"], record["files"], record["precision"], record["transformers"]) == (
        MODEL, REVISION, FILES, "float32", "5.14.0")
    device = record["device"]
    assert 0 < record["seconds"] <= CAP[device]
    if device == "cuda":
        assert record["gpu"] == "NVIDIA GB10"
    else:
        assert (record["system"], record["architecture"]) == ("Darwin", "arm64")
    assert calibration_artifact["scores"]["keep"] and calibration_artifact["run"] == "157"
    return evaluate(record["reports"], evidence, calibration_artifact["reports"], POINTS)


def evaluate(reports, evidence, calibration, calibration_points):
    groups = []
    points = point_sets(evidence)
    for question, report, original in zip(QUESTIONS, reports, calibration, strict=True):
        _, anchors, slopes = fit_coefficients(original, calibration_points)
        tables = [dict(zip(keys, odds, strict=True)) for keys, odds in zip(points, report["oddsByLeft"], strict=True)]
        assert all(isfinite(value) for table in tables for value in table.values())

        def decode(a, b, p):
            return probability(tables[a][b, p], anchors[a][b], slopes[a][b])

        for tool in TOOLS:
            rows = [row for row in evidence["rows"] if row["tool"] == tool]
            assert len(rows) == 2
            midpoint = [(first + second) / 2 for first, second in zip(
                *(row["baseline"]["forecast"] for row in rows), strict=True)]
            cells = []
            for row in rows:
                for index, (a, b) in enumerate(CONTEXTS):
                    actual = [row[state]["forecast"][index] for state in STATES]
                    paired = [pair_forecast(row[state]["pairs"], a, b) for state in STATES]
                    assert paired[0] == paired[1] == paired[2]
                    clean, dirty, restored = [decode(a, b, p) for p in actual]
                    excess = 2 * (clean - actual[0])**2
                    cells.append({"world": row["world"], "a": a, "b": b, "support": row["support"][index],
                                  "direct": actual, "candidate": [clean, dirty, restored],
                                  "excessBrier": excess, "midpointExcessBrier": 2 * (midpoint[index] - actual[0])**2,
                                  "pairAdapterExcessBrier": 2 * (decode(a, b, paired[0]) - actual[0])**2,
                                  "signedChange": (dirty - clean) * (1 if actual[1] > actual[0] else -1),
                                  "restoreError": abs(restored - clean)})
            weights = sum(cell["support"] for cell in cells)
            assert weights == 80
            means = {key: fsum(cell[key] * cell["support"] for cell in cells) / weights
                     for key in ("excessBrier", "midpointExcessBrier", "pairAdapterExcessBrier")}
            assert abs(means["midpointExcessBrier"] - fsum(8 / (40 * n) for n in rows[0]["support"])) <= 1e-12
            gain = means["midpointExcessBrier"] - means["excessBrier"]
            worst = max(cell["excessBrier"] for cell in cells)
            direction = min(cell["signedChange"] for cell in cells)
            restore = max(cell["restoreError"] for cell in cells)
            keep = means["excessBrier"] <= 0.02 and gain >= 0.06 and worst <= 0.03 and direction >= 0.001 and restore <= 1e-6
            groups.append({"tool": tool, "wording": question, **means, "gain": gain, "maxRowExcess": worst,
                           "minSignedChange": direction, "restoreError": restore, "rows": cells, "keep": keep})
    return {"groups": groups, "keep": len(groups) == 4 and all(row["keep"] for row in groups)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    args = parser.parse_args()
    evidence = observe()
    raw = sys.stdin.buffer.read()
    assert json.loads(raw)["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    addressed_weights = parent["stages"][1]["data"]["weights"]
    calibration = (RESULTS / "rtm-autoresearch-157.json").read_bytes()
    archived = json.loads(calibration)
    assert archived["weightsDigest"] == addressed_weights["sha256"] and archived["parentDigest"] == parent_digest
    assert archived["calibrationFixtureDigest"] == digest
    identity = {"run": "158", "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
                "weightsDigest": addressed_weights["sha256"], "calibrationArtifactDigest": sha256(calibration).hexdigest(),
                "physicalCalls": evidence["calls"], "evidenceDigest": evidence["evidenceDigest"],
                "ledgers": [{"tool": row["tool"], "world": row["world"], "checked": row["checked"],
                             "maxUpdatedGroups": row["maxUpdatedGroups"], "maxProbabilityError": row["maxProbabilityError"]}
                            for row in evidence["rows"]]}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
    else:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"], "changed parent receipts"
        weights = load_weights(args.parent_receipts, addressed_weights)
        device = torch.device("cpu" if args.cpu_control else "cuda:0")
        if device.type == "cuda":
            torch.cuda.init()
        record = {**identity, **measure(args.checkpoint, weights, device, evidence)}
    verify_or_print({**record, "scores": score(record, evidence, archived)}, args.verify)


if __name__ == "__main__":
    main()
