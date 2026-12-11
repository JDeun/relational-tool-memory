import argparse
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import sys
from time import monotonic

import torch

from observed_triple_witness import witness
from qwen35_checkpoint import FILES, MODEL, REVISION
from qwen_joint_pair import parent_record
from qwen_joint_pair_cue import frozen_readout, scales
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights, read_receipts
from two_mode_factorized import verify_or_print


QUESTIONS = (
    "Decoder one returned {a} and decoder two returned {cue}. Will decoder three fail? Answer:",
    "Given bits {a} and {cue} from the first two runs, does the last decoder return one? Answer:",
)
CALIBRATION = (0.125, 0.375, 0.5, 0.625, 0.875)
EVALUATION = (0.25, 0.5, 0.75)
POINTS = tuple(sorted(set(CALIBRATION + EVALUATION)))
STATES = ("baseline", "dirty", "restored")
CAP = {"cuda": 180, "cpu": 420}
CONTEXTS = ((0, 0), (0, 1), (1, 0), (1, 1))


def addressed(cue, p):
    total = 16 / (16 + 0.25)
    mass = total / 2
    row = [mass * (1 - p), mass * p, 0, 0, 0]
    start = cue * 5
    memory = [0.0] * 32
    memory[start:start + 5] = row
    memory[25] = total
    return cue, 16, 0, memory


def measure(checkpoint, weights, device):
    rows = [addressed(cue, p) for p in POINTS for cue in (0, 1)]

    def evaluate(read, started):
        reports = []
        for question in QUESTIONS:
            observations = [read(rows, question.replace("{a}", str(left))) for left in (0, 1)]
            reports.append({"oddsByLeft": observations})
            print(f"157: {device.type} wording {len(reports)} completed at {monotonic() - started:.1f}s",
                  file=sys.stderr, flush=True)
        return reports

    return frozen_readout(checkpoint, weights, device, CAP[device.type], evaluate)


def pair_forecast(projected, a, b):
    first = projected[1][a * 5:(a + 1) * 5]
    second = projected[2][b * 5:(b + 1) * 5]
    return (first[1] / sum(first) + second[1] / sum(second)) / 2


def fit_coefficients(report, points):
    assert len(report["oddsByLeft"]) == 2
    tables = [dict(zip(((cue, p) for p in points for cue in (0, 1)), odds, strict=True))
              for odds in report["oddsByLeft"]]
    assert all(isfinite(value) for table in tables for value in table.values())
    targets = torch.tensor([p for p in CALIBRATION for _ in (0, 1)], dtype=torch.float64)
    anchors = [[table[cue, 0.5] for cue in (0, 1)] for table in tables]
    by_left = [scales([table[cue, p] for p in CALIBRATION for cue in (0, 1)], targets, anchor)["byCue"]
               for table, anchor in zip(tables, anchors, strict=True)]
    return tables, anchors, by_left


def decoder_for(report):
    tables, anchors, by_left = fit_coefficients(report, POINTS)

    def decode(a, b, p):
        point = min(EVALUATION, key=lambda value: abs(value - p))
        assert abs(point - p) <= 1e-12
        return probability(tables[a][b, point], anchors[a][b], by_left[a][b])

    return decode, by_left


def score(record, evidence):
    assert (record["model"], record["revision"], record["files"], record["precision"], record["transformers"]) == (
        MODEL, REVISION, FILES, "float32", "5.14.0")
    device = record["device"]
    assert 0 < record["seconds"] <= CAP[device]
    if device == "cuda":
        assert record["gpu"] == "NVIDIA GB10"
    else:
        assert (record["system"], record["architecture"]) == ("Darwin", "arm64")
    groups = []
    for question, report in zip(QUESTIONS, record["reports"], strict=True):
        decode, calibration = decoder_for(report)
        for tool in ("compression", "csv"):
            losses, paired_losses, direction, restore = [], [], [], []
            predicted = []
            worlds = [row for row in evidence["rows"] if row["tool"] == tool]
            assert len(worlds) == 2
            for row in worlds:
                forecasts = []
                for index, (a, b) in enumerate(CONTEXTS):
                    direct = [row[state]["forecast"][index] for state in STATES]
                    paired = [pair_forecast(row[state]["pairs"], a, b) for state in STATES]
                    assert paired == [0.5] * 3
                    clean, dirty, restored = triple = [decode(a, b, p) for p in direct]
                    assert decode(a, b, paired[0]) == 0.5
                    losses.append(2 * (clean - direct[0])**2)
                    paired_losses.append(2 * (paired[0] - direct[0])**2)
                    direction.append((dirty - clean) * (1 if direct[1] > direct[0] else -1))
                    restore.append(abs(restored - clean))
                    forecasts.append(triple)
                predicted.append(forecasts)
            candidate = fsum(losses) / len(losses)
            paired = fsum(paired_losses) / len(paired_losses)
            gain = paired - candidate
            max_restore, min_change = max(restore), min(direction)
            groups.append({"tool": tool, "wording": question, "coefficients": calibration, "predictions": predicted,
                           "excessBrier": candidate, "pairExcessBrier": paired, "gain": gain,
                           "minSignedChange": min_change, "restoreError": max_restore,
                           "keep": gain >= 0.08 and candidate <= 0.02 and min_change >= 0.001 and max_restore <= 1e-6})
    return {"rows": groups, "keep": len(groups) == 4 and all(row["keep"] for row in groups)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    args = parser.parse_args()
    evidence = witness()
    path = Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-156.json"
    verify_or_print(evidence, path)
    raw = sys.stdin.buffer.read()
    assert json.loads(raw)["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    addressed_weight = parent["stages"][1]["data"]["weights"]
    identity = {"run": "157", "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
                "weightsDigest": addressed_weight["sha256"], "physicalCalls": evidence["calls"],
                "evidenceDigest": evidence["evidenceDigest"], "tripleWitnessDigest": sha256(path.read_bytes()).hexdigest()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
    else:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"], "changed parent receipts"
        weights = load_weights(args.parent_receipts, addressed_weight)
        device = torch.device("cpu" if args.cpu_control else "cuda:0")
        if device.type == "cuda":
            torch.cuda.init()
        record = {**identity, **measure(args.checkpoint, weights, device)}
    verify_or_print({**record, "scores": score(record, evidence)}, args.verify)


if __name__ == "__main__":
    main()
