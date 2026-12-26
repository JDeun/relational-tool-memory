"""Separate CPU stages. Never import the generator on the Dory worker."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_tide_fit as fit
import rtm_repair_memodaydory_tide_native as native
import rtm_repair_memodaydory_tide_policy as policy
import torch
from rtm_repair_memodaydory_duet_capture import hidden, load_native
from rtm_repair_memodaydory_tide_calls import emit, read, verify, visits

REG = "05a8a17132832f776fbf9d40759bc9dd7f286fd4"


def save(dest, stem, src, files, arrays):
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite private data")
    io.save(
        dest / (stem + ".json"),
        {
            "registration": REG,
            "stage": stem,
            "inputs": {f: io.sha(src / f) for f in files},
            "dory": core.REV,
            "torch": torch.__version__,
            "timed": False,
        },
        arrays,
    )


def checked(dest, src, stem):
    hashes = {
        f: h
        for h, f in (
            line.split() for line in (src / (stem + ".sha256")).read_text().splitlines()
        )
    }
    header = read(dest, stem)
    if (
        header["registration"] != REG
        or header["stage"] != stem
        or header["dory"] != core.REV
        or hashes[stem + ".npz"] != header["raw"]
    ):
        raise ValueError("Mismatched sealed bundle")
    for file, digest in header["inputs"].items():
        if (src / file).is_file() and io.sha(src / file) != digest:
            raise ValueError("Changed input")
    return io.load(dest / (stem + ".json"), hashes[stem + ".json"])


def layers(path):
    from safetensors import safe_open

    for name, expected in core.HASHES.items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Wrong checkpoint")
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    mapping = {
        k: v
        for k, v in index.items()
        if k.startswith(("model.layers.6.", "model.layers.8."))
    }
    weights = {}
    for shard in sorted(set(mapping.values())):
        with safe_open(path / shard, framework="pt", device="cpu") as sf:
            for key, file in mapping.items():
                if file == shard:
                    weights[key] = sf.get_tensor(key).float()
    return core.Dory(json.loads((path / "config.json").read_text()), weights)


def capture(src, dest):
    from tokenizers import Tokenizer

    path = dest.parent / "checkpoint"
    net = load_native(path, prefill=True)
    prompts = read(src, "prompts")
    if len(prompts) != 240 or len(set(prompts)) != 240:
        raise ValueError("Wrong prompts")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    ids = [[1] + tok.encode(p, add_special_tokens=False).ids for p in prompts]
    h = []
    lengths = []
    for i in range(0, len(ids), 8):
        states, n = hidden(net, ids[i : i + 8])
        h.append(states)
        lengths.append(n)
        print("completed batch", i // 8, flush=True)
    save(
        dest,
        "capture",
        src,
        ["prompts.json"],
        {"states": torch.cat(h).numpy(), "lengths": torch.cat(lengths).numpy()},
    )


def select(src, dest):
    if any((src / f).exists() for f in ("probes.json", "choices.json", "targets.json")):
        raise ValueError("Later phases cannot precede selection")
    cache = checked(dest, src, "capture")
    h = torch.from_numpy(cache["states"])
    if h.ndim != 2 or len(h) != 240:
        raise ValueError("Wrong cache")
    history = read(src, "history")
    training = read(src, "train")
    branches = read(src, "branches")
    train, val = history["train"], history["validation"]
    if len(train) != 864 or len(val) != 576:
        raise ValueError("Wrong split")
    net = layers(dest.parent / "checkpoint")
    bank = native.fit(net, h[:144])
    base = native.prepare(net, h[:144], bank)
    test = native.prepare(net, h[144:], bank)
    del net
    raw = {"cache_" + k: v.numpy() for k, v in test.items()}
    raw.update({"bank_" + k: v.numpy() for k, v in bank.items()})
    choices = {}
    for seed in fit.SEEDS:
        models = {}
        for arm in ("internal", "direct"):
            model = fit.train(
                base, train, branches, training, seed, direct=arm == "direct"
            )
            models[arm] = model
            raw.update(policy.store_model(model, f"{seed}_{arm}_"))
            print("completed fit", seed, arm, flush=True)
        selection, risk = policy.choose(val, test, models)
        choices[str(seed)] = selection
        raw.update({f"{seed}_{k}": v for k, v in risk.items()})
        print("completed choices", seed, flush=True)
    visits(choices, 576)
    save(
        dest,
        "policy",
        src,
        [
            "prompts.json",
            "history.json",
            "train.json",
            "branches.json",
            "capture.sha256",
        ],
        raw,
    )
    emit(dest, "choices", choices)


def answer(src, dest):
    if any((src / f).exists() for f in ("targets.json", "predictions.json")):
        raise ValueError("Targets must remain sealed")
    verify(src, "policy", "choices")
    raw = checked(dest, src, "policy")
    choices = read(src, "choices")
    observations = read(src, "probes")
    if any(
        set(calls) != requested
        for calls, requested in zip(observations, visits(choices, 576), strict=True)
    ):
        raise ValueError("Unrequested response")
    history = read(src, "history")["validation"]
    data = {
        k[6:]: torch.from_numpy(v) for k, v in raw.items() if k.startswith("cache_")
    }
    predictions = {}
    private = {}
    for seed in fit.SEEDS:
        models = {
            arm: policy.restore_model(raw, f"{seed}_{arm}_", arm == "direct")
            for arm in ("internal", "direct")
        }
        answers, detail = policy.forecast(
            history, data, models, choices[str(seed)], lambda i, k: observations[i][k]
        )
        predictions[str(seed)] = answers
        private.update({f"{seed}_{key}": v for key, v in detail.items()})
        print("completed forecasts", seed, flush=True)
    save(
        dest,
        "forecast",
        src,
        ["history.json", "choices.json", "policy.sha256", "probes.json"],
        private,
    )
    emit(dest, "predictions", predictions)


def replay(src, dest):
    verify(src, "policy", "choices")
    verify(src, "forecast", "predictions")
    raw = checked(dest, src, "forecast")
    emit(
        dest,
        "stats",
        policy.summarize(
            raw, read(src, "targets"), read(src, "predictions"), read(src, "choices")
        ),
    )
    print("completed replay", flush=True)


def run(stage, src, dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(
        (dest / (stage + ext)).exists() for ext in (".npz", ".json")
    ):
        raise ValueError("Expected fresh CPU phase")
    torch.set_num_interop_threads(1)
    torch.set_num_threads(6 if stage == "capture" else 1)
    torch.use_deterministic_algorithms(True)
    {"capture": capture, "policy": select, "forecast": answer, "replay": replay}[stage](
        src, dest
    )


if __name__ == "__main__":
    run(sys.argv[1], *map(Path, sys.argv[2:]))
