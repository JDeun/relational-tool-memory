import argparse
from hashlib import sha256
import json
from pathlib import Path
import signal
import sys
from time import monotonic

from qwen_archive_fp32_correction import changes
from qwen_archive_triple_transfer import cohorts, score
from qwen_gb10_addressed_precision import CAP, read_cohorts, validate
from qwen_joint_pair import parent_record
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CALIBRATION
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


def stock_error(actual, expected):
    assert actual.keys() == expected.keys()
    return max(abs(a - b) for key in actual for new, old in zip(actual[key], expected[key], strict=True)
               for x, y in zip(new["oddsByLeft"], old["oddsByLeft"], strict=True) for a, b in zip(x, y, strict=True))


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    assert json.loads(raw)["schema"] == "rtm/m4-pair-lm-fixture/1"
    fixture = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(fixture)
    weights = parent["stages"][1]["data"]["weights"]
    source = {run: (RESULTS / f"rtm-autoresearch-{run}.json").read_bytes() for run in (167, 168, 169, 170)}
    cal, archive, bf16, fp32 = (json.loads(content) for content in source.values())
    assert bf16["run"] == "169" and not bf16["scores"]["keep"] and bf16["archiveDigest"] == sha256(source[168]).hexdigest()
    assert fp32["run"] == "170" and fp32["scores"]["keep"] and fp32["bf16Control169Digest"] == sha256(source[169]).hexdigest()
    assert bf16["calibrationDigest"] == sha256(source[167]).hexdigest()
    assert (bf16["parentDigest"], bf16["weightsDigest"], bf16["fixtureDigest"]) == (parent_digest, weights["sha256"], fixture)
    fields = ("model", "revision", "files", "fixtureDigest", "parentDigest", "weightsDigest", "layer", "evidenceDigest")
    identity = {"run": "171", **{key: bf16[key] for key in fields},
                "archive168Digest": sha256(source[168]).hexdigest(), "bf16Control169Digest": sha256(source[169]).hexdigest(),
                "fp32Control170Digest": sha256(source[170]).hexdigest()}
    inputs = cohorts(archive)
    if args.checkpoint:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        parameters = load_weights(args.parent_receipts, weights)
        standards = [(b, p) for p in CALIBRATION for b in (0, 1)]
        started = monotonic()
        signal.alarm(CAP)
        measure = read_cohorts(args.checkpoint, "bf16", parameters, {"calibration": [standards] * 2, **inputs},
                               fp32_answer_head=True)
        signal.alarm(0)
        stock = {name: measure.pop(name) for name in inputs}
        measure.pop("calibration")
        unrounded = measure.pop("fp32AnswerOdds")
        calibration = unrounded.pop("calibration")
        record = {**identity, **measure, "stockOdds": stock, "odds": unrounded, "calibration": calibration,
                  "seconds": monotonic() - started}
    else:
        record = json.loads(args.verify.read_bytes())
    validate(record, identity, "bf16")
    assert all(record[key] == bf16[key] for key in ("cuda", "pytorch", "packages"))
    error = stock_error(record["stockOdds"], bf16["odds"])
    baseline = score({"odds": record["stockOdds"]}, cal["records"][0], archive, inputs)
    result = score(record, record, archive, inputs)
    tools = [group["tool"] for group in archive["groups"]]
    direction = {"stock": changes(record["stockOdds"], inputs, tools), "fp32Answers": changes(record["odds"], inputs, tools)}
    fraction = record["peakAllocatedBytes"] / fp32["peakAllocatedBytes"]
    verify_or_print({**record, "scores": result, "direction": direction, "stockScore": baseline,
                     "maxStockOddsError": error, "fp32AllocationFraction": fraction,
                     "keep": error <= 1e-6 and fraction <= 0.75 and result["keep"]}, args.verify)


if __name__ == "__main__":
    main()
