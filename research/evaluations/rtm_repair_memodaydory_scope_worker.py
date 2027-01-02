"""Separate CPU stages. Never import the generator on the Dory worker."""

import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_scope_capture as capture_ops
import rtm_repair_memodaydory_scope_policy as policy
import torch
from rtm_repair_memodaydory_scope_calls import emit, read, verify, visits

REG = "d18ddcb8df02d5b06e901b13391dac465e531d1d"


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


def capture(src, dest):
    capture_ops.capture(src, dest, save)


def select(src, dest):
    if any((src / f).exists() for f in ("probes.json", "choices.json", "targets.json")):
        raise ValueError("Later phases cannot precede selection")
    cache = checked(dest, src, "capture")
    history = read(src, "history")
    training = read(src, "train")
    branches = read(src, "branches")
    train, val = history["train"], history["validation"]
    if len(train) != 144 or len(val) != 144:
        raise ValueError("Wrong split")
    raw = {name: cache[name] for name in ("generalIdentity", "lengths")}
    if raw["generalIdentity"].shape != (8,) or raw["lengths"].shape != (192,):
        raise ValueError("Invalid capture")

    def panel(subset, rows):
        return policy.Panel(
            {
                k: torch.from_numpy(v[subset])
                for k, v in cache.items()
                if k not in ("lengths", "generalIdentity")
            },
            rows,
        )

    base = panel(slice(96), train)
    test = panel(slice(96, None), val)
    raw["priors"] = test.m.repeat_interleave(12, 0).numpy()
    choices = {}
    for seed in map(int, policy.SEEDS):
        models = {}
        for arm in ("internal", "direct", "linear"):
            model = policy.train(base, train, branches, training, seed, arm)
            models[arm] = model
            raw.update(
                {
                    f"{seed}_{arm}_{k}": v.detach().numpy()
                    for k, v in model.state_dict().items()
                }
            )
            print("completed fit", seed, arm, flush=True)
        selection, risk = policy.choose(test, models)
        choices[str(seed)] = selection
        raw.update({f"{seed}_{k}": v for k, v in risk.items()})
        print("completed choices", seed, flush=True)
    visits(choices, 144)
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
        for calls, requested in zip(observations, visits(choices, 144), strict=True)
    ):
        raise ValueError("Unrequested response")
    history = read(src, "history")["validation"]
    predictions = {}
    private = {}
    for seed in map(int, policy.SEEDS):
        mix = {
            k[len(str(seed)) + 1 :]: v
            for k, v in raw.items()
            if k.startswith(f"{seed}_mix_")
        }
        answers, detail = policy.forecast(
            history, mix, choices[str(seed)], lambda i, k: observations[i][k]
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
            raw,
            read(src, "targets"),
            read(src, "predictions"),
            read(src, "choices"),
            checked(dest, src, "policy"),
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
