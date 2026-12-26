"""Audit tokenizer defaults and repeat ordinary QA where they change input IDs."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import torch
from qwen_bridge import QwenBridge
from rtm_cross_backbone_evaluation import (
    Runtime,
    ordinary_logits,
    ordinary_metrics,
    scores,
)
from safetensors.torch import load_file
from transformers import AutoTokenizer


def audit_tokenizer(tokenizer, suites):
    audit = {}
    for suite, rows in suites.items():
        prompts = [row["prompt"] for row in rows]
        plain = tokenizer(prompts, add_special_tokens=False).input_ids
        native = tokenizer(prompts, add_special_tokens=True).input_ids
        prefixes = [new[:-len(old)] for old, new in zip(plain, native, strict=True) if old != new]
        assert all(new[-len(old):] == old for old, new in zip(plain, native, strict=True))
        assert len({tuple(prefix) for prefix in prefixes}) <= 1
        audit[suite] = {"cases": len(rows), "changed": len(prefixes), "addedTokenIds": prefixes[0] if prefixes else []}
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prior = json.loads(args.report.read_bytes())
    prepared = json.loads(args.fixtures.read_bytes())
    assert prior["publicInputs"] == prepared["publicInputs"]
    suites = prepared["public"]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
    token_audit = audit_tokenizer(tokenizer, suites)
    result = {"run": 673, "model": prior["model"], "revision": prior["revision"], "release": args.release,
              "sourceRun": prior["run"], "sourceBridgeSha256": prior["adaptation"]["sha256"], "tokenAudit": token_audit}
    if not any(entry["changed"] for entry in token_audit.values()):
        result.update(ordinary=prior["ordinary"], ordinaryLogitsEqual=prior["ordinaryLogitsEqual"],
                      method="identical_input_ids")
    else:
        with args.bridge.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == prior["adaptation"]["sha256"]
        precise = prior["adaptation"].get("preciseToolHead", False)
        runtime = Runtime(args.checkpoint, "cuda", precise_tool_head=precise)
        bridge = QwenBridge(runtime.layer_path, hidden_size=runtime.hidden_size).to(runtime.device)
        bridge.load_state_dict(load_file(args.bridge), strict=True)
        bridge.eval().requires_grad_(False)
        batch_size = prior["adaptation"]["batchSize"]
        before = list(ordinary_logits(runtime, suites, batch_size, add_special_tokens=True))
        tool = [(2 * row["route"] + row["cue"], row["masses"], row["observed"]) for row in prepared["signed"][:64]]
        values, _ = scores(runtime, tool, batch_size, bridge)
        expected = torch.tensor(values)
        assert len(expected) == len(tool) and torch.isfinite(expected).all()
        after = ordinary_logits(runtime, suites, batch_size, add_special_tokens=True)
        measured = ordinary_metrics(runtime, zip(before, after, strict=True))
        result.update(ordinary=measured, ordinaryLogitsEqual=all(item["maxLogitDelta"] == 0 for item in measured.values()),
                      method="replayed_native_tokenizer", interveningToolQueries=len(tool))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
