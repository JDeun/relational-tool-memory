"""Separate CPU stages. Never import the generator on the Dory worker."""

import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_ferry_capture as capture_ops
import rtm_repair_memodaydory_ferry_policy as policy
import torch
from rtm_repair_memodaydory_ferry_calls import emit, read, verify, visits

REG = "a815c870167d384efc00240542f60fc28f7e363e"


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
    if len(train) != 128 or len(val) != 128:
        raise ValueError("Wrong split")
    raw = {name: cache[name] for name in ("generalIdentity", "lengths")}
    if raw["generalIdentity"].shape != (8,) or raw["lengths"].shape != (96,):
        raise ValueError("Invalid capture")

    def panel(subset):
        return {
            k: torch.from_numpy(v[subset])
            for k, v in cache.items()
            if k not in ("lengths", "generalIdentity")
        }

    base = panel(slice(48))
    test = panel(slice(48, None))
    law, noise = policy.fit_law(train, branches, training)
    raw["law"] = law.numpy()
    raw["noise"] = np.array(noise)
    raw["distance"] = (test["ends"] - test["stops"]).numpy()
    table = policy.setup(train, law, train=True)
    evaluation = policy.setup(val, law, train=False)
    lanes, _ = policy.labels(train, training, train=True)
    choices = {}
    for seed in map(int, policy.SEEDS):
        models, center, ridge = policy.train(base, table, lanes, seed)
        raw[f"{seed}_center"] = center.numpy()
        raw[f"{seed}_ridge"] = ridge.numpy()
        for arm, model in models.items():
            raw.update(
                {
                    f"{seed}_model_{arm}_{k}": v.detach().numpy()
                    for k, v in model.state_dict().items()
                }
            )
        selection, risk = policy.choose(test, evaluation, noise, models, center, ridge)
        choices[str(seed)] = selection
        raw.update({f"{seed}_{k}": v for k, v in risk.items()})
        print("completed choices", seed, flush=True)
    visits(choices, 128)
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
        for calls, requested in zip(observations, visits(choices, 128), strict=True)
    ):
        raise ValueError("Unrequested response")
    history = read(src, "history")["validation"]
    table = policy.setup(history, torch.from_numpy(raw["law"]), train=False)
    predictions = {}
    private = {}
    for seed in map(int, policy.SEEDS):
        mix = {
            k[len(str(seed)) + 1 :]: v
            for k, v in raw.items()
            if k.startswith(f"{seed}_mix_")
        }
        answers, detail = policy.forecast(
            table,
            float(raw["noise"]),
            mix,
            choices[str(seed)],
            lambda i, k: observations[i][k],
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
            checked(dest, src, "policy"),
            read(src, "history")["validation"],
            read(src, "targets"),
            read(src, "choices"),
            read(src, "predictions"),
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
