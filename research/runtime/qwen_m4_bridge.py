import argparse
import hashlib
import json
from pathlib import Path
import signal
from time import monotonic

import torch
from transformers import __version__ as transformers_version

from qwen35_checkpoint import AFTER_LAYER, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge
from qwen_physical_lora import encode


FIELDS = (
    ("operation", "convert", "translate"), ("input", "m", "kg"), ("output", "cm", "g"),
    ("protocol", "rpc", "http"), ("schema", "scalar", "vector"), ("auth", "valid", "invalid"),
    ("network", "online", "offline"), ("size", "small", "large"), ("actions", "one", "two"),
)
ANSWERS = "ABCDE"
BATCH = 8
EPOCHS = 2
SHUFFLE_SEED = 13701


def prompt(state):
    public = [f"{name}={one if state >> (8 - i) & 1 else zero}" for i, (name, zero, one) in enumerate(FIELDS)]
    return (f"Tool call: {', '.join(public)}. Predict the result. "
            "A OK, B input rejected, C auth rejected, D transport error, E other error. Answer:")


def anchored_probabilities(prior, active, disabled):
    return 0.99 * (prior.log() + (active.double() - disabled.double())).softmax(dim=1) + 0.01 * prior


def train(checkpoint, package, source_digest):
    assert package["schema"] == "rtm/m4-qwen-bridge-input/1"
    assert len(package["trainStates"]) == 224 and len(package["states"]) == 128
    assert set(package["trainStates"]).isdisjoint(package["states"])
    assert list(package["vectors"]) == list(package["work"])
    assert len(package["work"]) == 7 and max(package["forecastErrors"].values()) <= 1e-8
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    signal.alarm(900)
    started = monotonic()
    tokenizer.padding_side = "left"
    input_states = package["trainStates"] + package["states"]
    inputs = encode(tokenizer, [prompt(state) for state in input_states]).to(device)
    answer_ids = [tokenizer(" " + answer, add_special_tokens=False).input_ids for answer in ANSWERS]
    assert all(len(tokens) == 1 for tokens in answer_ids)
    ids = [tokens[0] for tokens in answer_ids]
    assert len(set(ids)) == 5
    prior = torch.tensor(package["prior"], device=device, dtype=torch.float64)
    counts = torch.tensor(package["trainCounts"], device=device, dtype=torch.float64)
    assert prior.shape == (352, 5) and counts.shape == (224, 5)
    assert (prior > 0).all() and (counts.sum(dim=1) > 0).all()
    torch.testing.assert_close(prior.sum(dim=1), torch.ones_like(prior[:, 0]), rtol=0, atol=1e-12)
    assert (counts >= 0).all()
    states = torch.arange(len(prior), device=device)
    final_indices = states[len(counts):]
    layer_path = f"model.language_model.layers.{AFTER_LAYER}"

    def read(indices, bridge=None, memory=None):
        batch = {key: values[indices] for key, values in inputs.items()}
        ids_tensor = batch.pop("input_ids")
        if bridge is None:
            raw = model(ids_tensor, **batch, use_cache=False, logits_to_keep=1).logits[:, -1]
        else:
            raw = bridge.logits(model, ids_tensor, memory, **batch)
        return raw[:, ids]

    with torch.no_grad():
        baseline = torch.cat([read(indices) for indices in states.split(BATCH)])
        disabled_bridge = QwenBridge(layer_path).to(device)
        disabled = torch.cat([read(indices, disabled_bridge, baseline.new_zeros((BATCH, 64)))
                              for indices in states.split(BATCH)])
        zero_error = (anchored_probabilities(prior, disabled, baseline) - prior).abs().max().item()
        assert zero_error <= 1e-7

    rng = torch.Generator().manual_seed(SHUFFLE_SEED)
    batches = [indices.to(device) for _ in range(EPOCHS)
               for indices in torch.randperm(len(counts), generator=rng).split(BATCH)]
    outcomes, metrics, correction = {}, {}, {}
    for name, vectors in package["vectors"].items():
        fitted = torch.tensor(vectors["fitAndFinal"], device=device, dtype=torch.float32)
        wrong = torch.tensor(vectors["wrong"], device=device, dtype=torch.float32)
        restored = torch.tensor(vectors["restored"], device=device, dtype=torch.float32)
        assert fitted.shape == (352, 64) and wrong.shape == restored.shape == (128, 64)
        assert all(torch.isfinite(x).all() for x in (fitted, wrong, restored))
        bridge = QwenBridge(layer_path).to(device)
        optimizer = torch.optim.Adam(bridge.parameters(), lr=0.002)
        torch.cuda.synchronize(device)
        fit_started = monotonic()
        losses = []
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            forecast = anchored_probabilities(prior[indices], read(indices, bridge, fitted[indices]), baseline[indices])
            observations = counts[indices]
            loss = -(observations * forecast.log()).sum() / observations.sum()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bridge.parameters())
            optimizer.step()
            bridge.project()
            losses.append(loss.item())
        torch.cuda.synchronize(device)
        metrics[name] = {"parameters": sum(p.numel() for p in bridge.parameters()),
                         "forwards": len(losses), "backwards": len(losses),
                         "paddedTokens": len(losses) * BATCH * inputs.input_ids.shape[1],
                         "fitSeconds": monotonic() - fit_started, "loss": losses,
                         "projectionNorm": bridge.projection.double().norm().item()}

        def predict(memory):
            with torch.no_grad():
                return torch.cat([anchored_probabilities(prior[indices], read(indices, bridge, rows), baseline[indices])
                                  for indices, rows in zip(final_indices.split(BATCH), memory.split(BATCH), strict=True)])

        clean = predict(fitted[len(counts):])
        after_wrong = predict(wrong)
        after_restore = predict(restored)
        correction[name] = {"wrongDelta": (clean - after_wrong).abs().max().item(),
                            "restoreError": (clean - after_restore).abs().max().item()}
        outcomes[name] = clean.tolist()

    outcomes["unit"] = prior[len(counts):].tolist()
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    elapsed = monotonic() - started
    assert elapsed <= 900
    signal.alarm(0)
    identity = {key: package[key] for key in ("fixtureDigest", "states", "searchGroups", "support", "work")}
    return {"schema": "rtm/m4-learned-families/1", "variant": "qwen-memory", **identity,
            "device": "cuda", "forecasts": outcomes, "bridge": {
                "model": MODEL, "revision": REVISION, "precision": "float32", "layer": AFTER_LAYER,
                "gpu": torch.cuda.get_device_name(device), "pytorch": torch.__version__,
                "cuda": torch.version.cuda, "transformers": transformers_version, "seconds": elapsed,
                "sourceDigest": source_digest, "encoderDevice": package["device"],
                "standaloneForecastErrors": package["forecastErrors"], "trainStates": len(counts),
                "shuffleSeed": SHUFFLE_SEED, "epochs": EPOCHS, "zeroError": zero_error,
                "correctionSource": package["correction"], "correction": correction, "training": metrics,
            }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    args = parser.parse_args()
    raw = args.memory.read_bytes()
    result = train(args.checkpoint, json.loads(raw), hashlib.sha256(raw).hexdigest())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
