"""GB10, CPU only. No validation targets are shipped to the fitting job."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_duet_fit as fit
import torch
from rtm_repair_memodaydory_duet_bits import decide, scores
from rtm_repair_memodaydory_duet_capture import load_native

REGISTER = "966d44f98f3c27d7d069ec698d4524897daaaaa9"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def checked(root, manifest, stem):
    digests = {
        name: h
        for h, name in (row.split() for row in manifest.read_text().splitlines())
    }
    for ext in ("npz", "json"):
        file = stem + "." + ext
        if io.sha(root / file) != digests[file]:
            raise ValueError("Unsealed " + file)
    return io.load(root / (stem + ".json"), digests[stem + ".json"])


def fit_all(src, dest):
    if any(
        (src / name).exists() for name in ("targets.json", "predictions.json")
    ) or any(
        (dest / name).exists()
        for name in ("targets.json", "predictions.json", "trace.npz", "trace.json")
    ):
        raise FileExistsError("Fit must precede outcomes and forecasts")
    cache = checked(dest, src / "capture.sha256", "cache")
    header = read(dest / "cache.json")
    if (
        header["prompts"] != io.sha(src / "prompts.json")
        or header["checkpoint"] != core.REV
        or header["layer"] != 5
    ):
        raise ValueError("Wrong prefill")
    history = read(src / "history.json")
    training = read(src / "train.json")
    if (
        set(history) != {"train", "validation"}
        or {len(history[k]) for k in history} != {768}
        or len(training) != 768
        or any(type(y) is not int or y not in (0, 1) for y in training)
    ):
        raise ValueError("Bad training panel")
    y = torch.tensor(training, dtype=torch.float64)
    inputs = torch.stack(
        [fit.features(history["train"], mode) for mode in fit.BRANCHES]
    )
    net = load_native(dest.parent / "checkpoint", prefill=False)
    bank, train_data, validation = fit.prepare(net, torch.from_numpy(cache["states"]))
    del net
    raw = {k: v.numpy() for k, v in bank.items()}
    for seed in fit.SEEDS:
        models = {}
        for arm in ("chosen", "single", "memory"):
            models[arm] = fit.train(train_data, inputs, y, seed, arm)
            print("completed fit", seed, arm, flush=True)
        result = fit.infer(validation, history["validation"], models)
        raw.update({f"{seed}_{name}": v for name, v in result.items()})
        print("completed forecasts", seed, flush=True)
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ArithmeticError("Nonfinite trace")
    metadata = {
        "registration": REGISTER,
        "checkpoint": core.REV,
        "sha": {
            key: io.sha(src / key)
            for key in ("train.json", "history.json", "prompts.json", "capture.sha256")
        },
        "dtype": "float64",
        "threads": 1,
        "seeds": list(fit.SEEDS),
        "steps": 128,
        "timed": False,
        "torch": torch.__version__,
    }
    io.save(dest / "trace.json", metadata, raw)
    save(dest / "predictions.json", decide(raw))


def replay(src, dest):
    if (dest / "stats.json").exists() or io.sha(src / "predictions.json") != io.sha(
        dest / "predictions.json"
    ):
        raise ValueError("Require fresh replay and byte-identical forecasts")
    raw = checked(dest, src / "outputs.sha256", "trace")
    stats = scores(raw, read(src / "targets.json"), read(src / "predictions.json"))
    for seed, metrics in stats.items():
        metrics["stateChanged"] = not np.array_equal(
            raw[seed + "_hashZero"], raw[seed + "_hashA"]
        )
        metrics["shiftRestored"] = np.array_equal(
            raw[seed + "_chosen_delta"], raw[seed + "_restored_delta"]
        )
    save(dest / "stats.json", stats)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU job only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    {"fit": fit_all, "replay": replay}[sys.argv[1]](*map(Path, sys.argv[2:]))
