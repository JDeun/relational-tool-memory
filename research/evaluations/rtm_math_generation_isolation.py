"""Evaluate held GSM8K generations around a real RTM bridge read."""

import argparse
import json
import re
from decimal import Decimal
from hashlib import file_digest, sha256
from pathlib import Path

import torch
from rtm_cross_backbone_evaluation import (
    QwenBridge,
    Runtime,
    chunks,
    scores,
    verify_checkpoint,
)
from safetensors.torch import load_file
from transformers import GenerationConfig

RUN = 676
TRAIN_DEMOS = 4
HELD = 48
MAX_TOKENS = 192
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
FINAL = re.compile(r"####[ \t]*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")


def numeric(answer):
    markers = FINAL.findall(answer)
    return str(Decimal(markers[-1].replace(",", "")).normalize()) if markers else None


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def prepare(source, output):
    from pyarrow import parquet

    assert (source / "revision").read_text().strip() == GSM8K_REVISION
    chosen = {}
    for split, count in (("train", TRAIN_DEMOS), ("test", HELD)):
        rows = parquet.read_table(source / f"{split}.parquet").to_pylist()
        subset = sorted(rows, key=lambda row: sha256(f"rtm/{RUN}/{split}/{row['question']}".encode()).hexdigest())[:count]
        assert len(subset) == count and all(numeric(row["answer"]) is not None for row in subset)
        chosen[split] = subset
    assert not {row["question"] for row in chosen["train"]} & {row["question"] for row in chosen["test"]}
    chosen["datasetRevision"] = GSM8K_REVISION
    chosen["sourceSha256"] = {split: hash_file(source / f"{split}.parquet") for split in ("train", "test")}
    output.write_text(json.dumps(chosen, sort_keys=True, ensure_ascii=False))


def format_prompt(demos, row):
    examples = "\n\n".join(f"Question: {item['question']}\nAnswer: {item['answer']}" for item in demos)
    return f"{examples}\n\nQuestion: {row['question']}\nAnswer:"


@torch.inference_mode()
def generate(runtime, prompts, batch_size):
    answers, tokens = [], []
    params = GenerationConfig(max_new_tokens=MAX_TOKENS, do_sample=False, use_cache=True,
                              eos_token_id=runtime.tokenizer.eos_token_id, pad_token_id=runtime.tokenizer.pad_token_id)
    for group in chunks(prompts, batch_size):
        inputs = runtime.tokenizer(group, padding=True, add_special_tokens=True, return_tensors="pt").to(runtime.device)
        result = runtime.model.generate(**inputs, generation_config=params, tokenizer=runtime.tokenizer,
                                        stop_strings=["\nQuestion:"])
        continuation = result[:, inputs.input_ids.shape[1]:]
        answers.extend(runtime.tokenizer.batch_decode(continuation, skip_special_tokens=True))
        tokens.extend(continuation.tolist())
    return answers, tokens


def evaluate(args):
    torch.set_num_threads(4)
    prior = json.loads(args.report.read_bytes())
    dataset = json.loads(args.fixtures.read_bytes())
    evidence = json.loads(args.tool_fixtures.read_bytes())
    repo, revision = verify_checkpoint(args.model, args.checkpoint)
    assert (prior["model"], prior["revision"]) == (repo, revision)
    assert prior["signedSeal"] == evidence["signedSeal"] and dataset["datasetRevision"] == GSM8K_REVISION
    bridge_hash = hash_file(args.bridge)
    assert bridge_hash == prior["adaptation"]["sha256"]
    runtime = Runtime(args.checkpoint, args.device, precise_tool_head=prior["adaptation"].get("preciseToolHead", False))
    assert runtime.layer_path == prior["adaptation"]["layer"]
    bridge = QwenBridge(runtime.layer_path, hidden_size=runtime.hidden_size).to(runtime.device)
    bridge.load_state_dict(load_file(args.bridge), strict=True)
    bridge.eval().requires_grad_(False)
    prompts = [format_prompt(dataset["train"], row) for row in dataset["test"]]
    before, before_tokens = generate(runtime, prompts, args.batch_size)
    tool_inputs = [(2 * row["route"] + row["cue"], row["masses"], .5) for row in evidence["signed"][:64]]
    predictions, _ = scores(runtime, tool_inputs, args.batch_size, bridge)
    assert len(predictions) == 64 and torch.isfinite(torch.tensor(predictions)).all()
    after, after_tokens = generate(runtime, prompts, args.batch_size)
    rows = []
    for prompt, held, left, right, old_ids, new_ids in zip(prompts, dataset["test"], before, after,
                                                          before_tokens, after_tokens, strict=True):
        expected = numeric(held["answer"])
        rows.append({"promptSha256": sha256(prompt.encode()).hexdigest(), "expected": expected,
                     "before": left, "after": right, "beforeCorrect": numeric(left) == expected,
                     "afterCorrect": numeric(right) == expected, "equalTokens": old_ids == new_ids,
                     "afterParseable": numeric(right) is not None})
    return {"run": RUN, "release": args.release, "model": repo, "revision": revision,
            "bridgeSha256": bridge_hash, "sourceRun": prior["run"], "datasetRevision": GSM8K_REVISION,
            "fixtureSha256": hash_file(args.fixtures), "datasetSha256": dataset["sourceSha256"],
            "shots": TRAIN_DEMOS, "maxNewTokens": MAX_TOKENS, "cases": len(rows), "toolQueriesBetween": len(tool_inputs),
            "beforeCorrect": sum(row["beforeCorrect"] for row in rows),
            "afterCorrect": sum(row["afterCorrect"] for row in rows),
            "parseable": sum(row["afterParseable"] for row in rows),
            "identicalGenerations": sum(row["equalTokens"] for row in rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="phase", required=True)
    fetcher = modes.add_parser("prepare")
    fetcher.add_argument("--source", type=Path, required=True)
    fetcher.add_argument("--output", type=Path, required=True)
    runner = modes.add_parser("evaluate")
    for option in ("checkpoint", "report", "bridge", "fixtures", "tool-fixtures"):
        runner.add_argument(f"--{option}", type=Path, required=True)
    runner.add_argument("--model", required=True)
    runner.add_argument("--release", required=True)
    runner.add_argument("--batch-size", type=int, default=12)
    runner.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    options = parser.parse_args()
    if options.phase == "prepare":
        prepare(options.source, options.output)
    else:
        if options.batch_size < 1:
            parser.error("Batch size must be positive.")
        print(json.dumps(evaluate(options), sort_keys=True, indent=2, allow_nan=False))
