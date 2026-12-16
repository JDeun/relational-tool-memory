"""Fit a frozen-backbone RTM bridge and compare tool and ordinary QA readouts."""

import argparse
import json
import sys
from hashlib import file_digest
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import rtm_learned_approval_support as support
import torch
import transformers
from qwen_bridge import (
    HYPOTHESIS_MASKS,
    PROJECTION_CAP,
    QwenBridge,
    fit_affine,
    joint_hypothesis_vectors,
)
from safetensors.torch import save_file
from torch.nn.functional import binary_cross_entropy_with_logits, linear
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

RUN = 671
SEED = 67101
TRAIN = 1024
CALIBRATION = 256
CALIBRATION_TEST = 128
MODEL_REVISION = {
    "qwen-08b": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
    "qwen-2b": ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"),
    "qwen-4b": ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b"),
    "gemma-e2b": ("google/gemma-4-E2B", "433813a669639fd7eaa83155828e9000ed357d53"),
    "gemma-e4b": ("google/gemma-4-E4B", "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"),
    "gemma-12b": ("google/gemma-4-12B", "1a2c7729392586f5ecddae8807ee2ef741eabb9a"),
    "olmo-1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"),
    "olmo3-7b": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
}
TEXT_ONLY = {"olmo2", "olmo3"}
LAYER_PATH = {"qwen3_5": "model.language_model.layers", "gemma4": "model.language_model.layers",
              "gemma4_unified": "model.language_model.layers", "olmo2": "model.layers", "olmo3": "model.layers"}


def tool_prompt(context, evidence=None):
    route, cue = divmod(context, 2)
    prefix = f"Tool review. Execution route {route}. Request group {cue}.\n"
    if evidence is not None:
        masses = ", ".join(f"{m:.7f}" for m in evidence)
        prefix += f"Probability by failure mask 0 to 15: [{masses}]. The low bit marks a failure.\n"
    return prefix + "Does the next call fail?\nA. No\nB. Yes\nAnswer:"


class Runtime:
    def __init__(self, checkpoint, device, *, precise_tool_head=False):
        self.device = torch.device(device)
        self.precise_tool_head = precise_tool_head
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        self.family = config.model_type
        loader = AutoModelForCausalLM if self.family in TEXT_ONLY else AutoModelForImageTextToText
        self.model = loader.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False,
                                            use_safetensors=True, dtype=dtype, attn_implementation="eager")
        self.model = self.model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        layers = self.model.get_submodule(LAYER_PATH[self.family])
        self.layer_path = f"{LAYER_PATH[self.family]}.{len(layers) // 2 - 1}"
        self.layer = self.model.get_submodule(self.layer_path)
        self.hidden_size = getattr(config, "text_config", config).hidden_size
        root = self.tokenizer("Answer:", add_special_tokens=False).input_ids
        choices = [self.tokenizer(f"Answer: {letter}", add_special_tokens=False).input_ids for letter in "ABCD"]
        if not all(ids[:-1] == root for ids in choices) or len({ids[-1] for ids in choices}) != 4:
            raise ValueError("Answer choices must be distinct single-token continuations.")
        self.choices = [ids[-1] for ids in choices]

    def batch(self, texts, *, add_special_tokens=False):
        batch = self.tokenizer(texts, padding=True, add_special_tokens=add_special_tokens, return_tensors="pt").to(self.device)
        batch["position_ids"] = (batch.attention_mask.cumsum(dim=1) - 1).clamp_min(0)
        return batch

    def logits(self, batch):
        return self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def tool_columns(self, batch):
        columns = self.choices[:2]
        if not self.precise_tool_head:
            return self.logits(batch)[:, columns]

        def float_head(layer, args, _result):
            weights = layer.weight[columns].float()
            bias = None if layer.bias is None else layer.bias[columns].float()
            return linear(args[0].float(), weights, bias)

        with self.model.get_output_embeddings().register_forward_hook(float_head):
            return self.logits(batch)

    def odds(self, batch, bridge=None, memory=None, *, offset=None):
        if bridge is None and offset is None:
            output = self.tool_columns(batch)
        else:
            def inject(_module, _args, result):
                hidden = result[0] if isinstance(result, tuple) else result
                final = hidden[:, -1].float()
                residual = bridge(final, memory) if offset is None else offset
                updated = (final + residual).to(hidden.dtype)
                joined = torch.cat((hidden[:, :-1], updated.unsqueeze(1)), dim=1)
                return (joined, *result[1:]) if isinstance(result, tuple) else joined

            with self.layer.register_forward_hook(inject):
                output = self.tool_columns(batch)
        return output[:, 1] - output[:, 0]


def chunks(values, size):
    for index in range(0, len(values), size):
        yield values[index:index + size]


def synthetic(count, seed):
    rng = np.random.default_rng(seed)
    contexts = rng.permutation(np.arange(count) % 4)
    probability = rng.uniform(.015, .985, count)
    masses = np.empty((count, 16), dtype=np.float32)
    masses[:, ::2] = rng.dirichlet(np.full(8, .35), count) * (1 - probability[:, None])
    masses[:, 1::2] = rng.dirichlet(np.full(8, .35), count) * probability[:, None]
    return [(int(ctx), mass.tolist(), float(probability[i])) for i, (ctx, mass) in enumerate(zip(contexts, masses, strict=True))]


def tensors(runtime, rows, *, textual=False):
    contexts = [ctx for ctx, *_ in rows]
    texts = [tool_prompt(ctx, masses if textual else None) for ctx, masses, _ in rows]
    mass = torch.tensor([mass for _, mass, _ in rows], dtype=torch.float32, device=runtime.device)
    cues = torch.tensor([ctx % 2 for ctx in contexts], device=runtime.device)
    labels = torch.tensor([value for _, _, value in rows], dtype=torch.float32, device=runtime.device)
    return runtime.batch(texts), joint_hypothesis_vectors(mass, cues), labels


def seed_readout(runtime, bridge, batch, cap):
    offset = torch.zeros((4, runtime.hidden_size), device=runtime.device, requires_grad=True)
    gradient, = torch.autograd.grad(runtime.odds(batch, offset=offset).sum(), offset)
    sensitivity = gradient.detach().cpu().double()
    direction = torch.linalg.pinv(sensitivity, rtol=.001) @ torch.ones(4, dtype=torch.float64)
    if not torch.isfinite(direction).all() or torch.linalg.vector_norm(direction) == 0:
        raise RuntimeError("Cannot initialize a finite nonzero readout direction.")
    with torch.no_grad():
        polarity = bridge.projection.new_tensor([-1, 1] * 8)
        bridge.projection[:, HYPOTHESIS_MASKS] = direction.to(bridge.projection)[:, None] * polarity * 4
        bridge.project(cap)


def fit(runtime, batch_size, seed):
    bridge = QwenBridge(runtime.layer_path, hidden_size=runtime.hidden_size).to(runtime.device)
    base_input = runtime.batch([tool_prompt(ctx) for ctx in range(4)])
    precise = runtime.precise_tool_head
    cap, scale = (2., 1.) if precise else (PROJECTION_CAP, 8.)
    if precise:
        seed_readout(runtime, bridge, base_input, cap)
    optimizer = torch.optim.Adam(bridge.parameters(), lr=.0004 if precise else .002)
    with torch.no_grad():
        baseline = runtime.odds(base_input)
    losses = []
    for rows in chunks(synthetic(TRAIN, seed), batch_size):
        optimizer.zero_grad(set_to_none=True)
        batch, memory, labels = tensors(runtime, rows)
        contexts = [ctx for ctx, *_ in rows]
        logits = (runtime.odds(batch, bridge, memory) - baseline[contexts]) * scale
        loss = binary_cross_entropy_with_logits(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite RTM training loss.")
        loss.backward()
        optimizer.step()
        bridge.project(cap)
        losses.append(float(loss.detach()))
    return bridge.eval().requires_grad_(False), losses


@torch.inference_mode()
def scores(runtime, rows, batch_size, bridge=None, *, textual=False, timed=False):
    result, times = [], []
    for items in chunks(rows, batch_size):
        batch, memory, _ = tensors(runtime, items, textual=textual)
        if timed and runtime.device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        result.extend(runtime.odds(batch, bridge, memory).tolist())
        if timed:
            times.append((perf_counter() - start) / len(items) * 1000)
    return result, times


def calibration(runtime, bridge, batch_size, seed, textual):
    rows = synthetic(CALIBRATION, seed + 1)
    values, _ = scores(runtime, rows, batch_size, bridge, textual=textual)
    return [fit_affine([val for (ctx, *_), val in zip(rows, values, strict=True) if ctx == key],
                       [p for ctx, _, p in rows if ctx == key]) for key in range(4)]


def probabilities(rows, logits, coefficients):
    output = [coefficients[ctx]["scale"] * val + coefficients[ctx]["bias"]
              for (ctx, *_), val in zip(rows, logits, strict=True)]
    return torch.tensor(output, dtype=torch.float64).sigmoid().tolist()


def tool_evaluation(runtime, bridge, cases, batch_size, seed):
    fit_memory = calibration(runtime, bridge, batch_size, seed, False)
    fit_text = calibration(runtime, None, batch_size, seed, True)
    anchors = synthetic(CALIBRATION_TEST, seed + 2)
    anchor_logits, _ = scores(runtime, anchors, batch_size, bridge)
    anchor_mae = np.mean([abs(row[2] - value) for row, value in
                          zip(anchors, probabilities(anchors, anchor_logits, fit_memory), strict=True)])
    rows = [(2 * case["route"] + case["cue"], case["masses"], case["observed"]) for case in cases]
    memory, embed_times = scores(runtime, rows, batch_size, bridge, timed=True)
    text, _ = scores(runtime, rows, batch_size, textual=True)
    base, _ = scores(runtime, [(ctx, (0.,) * 16, label) for ctx, _, label in rows], batch_size)
    predictions = {"RTM": probabilities(rows, memory, fit_memory), "textMemory": probabilities(rows, text, fit_text),
                   "baseNoEvidence": torch.tensor(base, dtype=torch.float64).sigmoid().tolist(),
                   "exactLearned": [sum(case["masses"][1::2]) for case in cases]}
    for arm, name in (("structural", "inferredDirect"), ("empirical", "sameHistoryDirect"), ("releasedQwen", "qwenJoint")):
        predictions[arm] = [case["controls"][name] for case in cases]
    diagnostics = {"anchorMAE": float(anchor_mae), "embedMedianMsPerCase": median(embed_times),
                   "calibration": {"RTM": fit_memory, "textMemory": fit_text}}
    return predictions, diagnostics


def tool_metrics(cases, predictions):
    outcomes = np.array([case["observed"] for case in cases])
    novel = np.array([case["novel"] for case in cases])
    losses = {name: (np.array(values) - outcomes) ** 2 for name, values in predictions.items()}
    draws = []
    for split in ("a", "b"):
        indices = np.array([i for i, case in enumerate(cases) if case["split"] == split])
        groups = [{"effective": {"request": {"scope_id": cases[i]["scope"]}}, "tool": cases[i]["tool"]} for i in indices]
        draws.append(indices[support.block_draws(groups)])
    draws[1] = draws[1][np.random.default_rng(RUN).permutation(len(draws[1]))]
    gains = {}
    for name, values in losses.items():
        if name == "RTM":
            continue
        improvement = values - losses["RTM"]
        estimate = (improvement[draws[0]].mean(axis=1) + improvement[draws[1]].mean(axis=1)) / 2
        gains[name] = {"overall": float(improvement.mean()), "novel": float(improvement[novel].mean()),
                       "interval": np.quantile(estimate, [.025, .975]).tolist()}
    domains = ("structural", "empirical")
    return {"cases": len(cases), "brier": {name: float(vals.mean()) for name, vals in losses.items()}, "compared": gains,
            "passesPredictiveGate": gains["structural"]["overall"] >= .005
            and all(gains[name]["interval"][0] > 0 and gains[name]["novel"] >= 0 for name in domains)}


@torch.inference_mode()
def ordinary_logits(runtime, tests, batch_size, *, add_special_tokens=False):
    for suite, rows in tests.items():
        for part in chunks(rows, batch_size):
            batch = runtime.batch([row["prompt"] for row in part], add_special_tokens=add_special_tokens)
            logits = runtime.logits(batch)
            yield suite, part, logits.cpu()


def ordinary_metrics(runtime, ordinary):
    suites = {}
    for (suite, rows, old), (current, same_rows, new) in ordinary:
        assert suite == current and rows == same_rows
        item = suites.setdefault(suite, {"cases": 0, "beforeCorrect": 0, "afterCorrect": 0, "beforeLogLoss": 0.,
                                        "afterLogLoss": 0., "maxLogitDelta": 0., "changedChoices": 0})
        expected = torch.tensor([row["label"] for row in rows])
        before, after = (batch[:, runtime.choices] for batch in (old, new))
        item["cases"] += len(rows)
        item["beforeCorrect"] += int((before.argmax(-1) == expected).sum())
        item["afterCorrect"] += int((after.argmax(-1) == expected).sum())
        item["beforeLogLoss"] += float(torch.nn.functional.cross_entropy(before, expected, reduction="sum"))
        item["afterLogLoss"] += float(torch.nn.functional.cross_entropy(after, expected, reduction="sum"))
        item["changedChoices"] += int((before.argmax(-1) != after.argmax(-1)).sum())
        item["maxLogitDelta"] = max(item["maxLogitDelta"], float((old - new).abs().max()))
    for item in suites.values():
        item["beforeLogLoss"] /= item["cases"]
        item["afterLogLoss"] /= item["cases"]
    return suites


def verify_checkpoint(model, checkpoint):
    repo, revision = MODEL_REVISION[model]
    if model != "qwen-08b":
        source = json.loads((checkpoint / "rtm-source.json").read_text())
        assert (source["repo"], source["revision"]) == (repo, revision)
        assert all((checkpoint / name).is_file() for name in source["files"])
    return repo, revision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_REVISION)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--release")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--precise-tool-head", action="store_true")
    parser.add_argument("--extended", action="store_true", help="R675 with native-tokenizer public evaluation.")
    parser.add_argument("--bridge-output", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.audit is not None:
        stored = json.loads(args.audit.read_bytes())
        inputs = json.loads(args.fixtures.read_bytes())
        assert stored["run"] in (RUN, RUN + 1, 675) and stored["signedSeal"] == inputs["signedSeal"]
        assert stored["publicInputs"] == inputs["publicInputs"]
        assert all(len(p) == len(inputs["signed"]) for p in stored["predictions"].values())
        stored["tool"]["trials"] = tool_metrics(inputs["signed"], stored["predictions"])
        print(json.dumps(stored, sort_keys=True, indent=2, allow_nan=False))
        return
    if not all((args.model, args.checkpoint, args.release, args.bridge_output)):
        parser.error("Training requires a model, checkpoint, release, and bridge output path.")
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.extended and not args.precise_tool_head:
        parser.error("R675 uses the fixed higher-precision tool readout.")
    repo, revision = verify_checkpoint(args.model, args.checkpoint)
    run = 675 if args.extended else RUN + args.precise_tool_head
    seed = SEED if run == RUN else 67201
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    start = perf_counter()
    runtime = Runtime(args.checkpoint, args.device, precise_tool_head=args.precise_tool_head)
    print(f"{args.model}: loaded {runtime.family} {runtime.hidden_size} {runtime.layer_path}", file=sys.stderr, flush=True)
    bridge, losses = fit(runtime, args.batch_size, seed)
    print(f"{args.model}: trained {len(losses)} bridge updates", file=sys.stderr, flush=True)
    fixtures = json.loads(args.fixtures.read_bytes())
    baseline = list(ordinary_logits(runtime, fixtures["public"], args.batch_size, add_special_tokens=args.extended))
    native_cases = {}
    if run == 672 and runtime.family == "gemma4":
        native_cases = {suite: rows[:16] for suite, rows in fixtures["public"].items()}
    native_before = list(ordinary_logits(runtime, native_cases, args.batch_size, add_special_tokens=True))
    predictions, diagnostics = tool_evaluation(runtime, bridge, fixtures["signed"], args.batch_size, seed)
    print(f"{args.model}: completed tool estimates", file=sys.stderr, flush=True)
    public_after = ordinary_logits(runtime, fixtures["public"], args.batch_size, add_special_tokens=args.extended)
    ordinary = ordinary_metrics(runtime, zip(baseline, public_after, strict=True))
    diagnostics.update(trials=tool_metrics(fixtures["signed"], predictions))
    save_file({key: tensor.cpu() for key, tensor in bridge.state_dict().items()}, args.bridge_output)
    with args.bridge_output.open("rb") as stream:
        bridge_hash = file_digest(stream, "sha256").hexdigest()
    result = {"run": run, "release": args.release, "model": repo, "revision": revision,
              "environment": {"device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                              "precision": str(next(runtime.model.parameters()).dtype),
                              "pytorch": torch.__version__, "transformers": transformers.__version__},
              "adaptation": {"layer": runtime.layer_path, "hiddenSize": runtime.hidden_size,
                             "parameters": sum(p.numel() for p in bridge.parameters()),
                             "steps": len(losses), "firstLoss": losses[0], "lastLoss": losses[-1],
                             "sha256": bridge_hash, "batchSize": args.batch_size, "preciseToolHead": args.precise_tool_head,
                             "seed": seed},
              "ordinary": ordinary, "ordinaryLogitsEqual": all(v["maxLogitDelta"] == 0 for v in ordinary.values()),
              "ordinaryTokenizerDefault": args.extended,
              "tool": diagnostics, "predictions": predictions, "signedSeal": fixtures["signedSeal"],
              "mmluRevision": fixtures["mmluRevision"], "weightsSha256": fixtures["weightsSha256"],
              "publicInputs": fixtures["publicInputs"], "seconds": perf_counter() - start}
    if native_cases:
        plain = list(ordinary_logits(runtime, native_cases, args.batch_size))
        native_after = ordinary_logits(runtime, native_cases, args.batch_size, add_special_tokens=True)
        result["nativeTokenizerDiagnostic"] = {
            "defaultSpecialTokens": ordinary_metrics(runtime, zip(native_before, native_after, strict=True)),
            "withoutSpecialTokens": ordinary_metrics(runtime, zip(plain, plain, strict=True)),
        }
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
