"""REED device stages. Every stage must see the exact preceding public seals.

Only file digests and the final Boolean hypothesis checks can be reported.
The archive itself is built from the research branch, never from the device.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

REGISTER = "8ca8b5f572b891d53835a03299240fbea6fcd1fc"
PHASES = {
    "seed": [[], ["seed.bin"]],
    "prompts": [["seed.bin"], ["prompts.json"]],
    "train": [["seed.bin"], ["training.json"]],
    "capture": [["prompts.json"], ["capture.npz"]],
    "fit": [["training.json", "capture.npz"], ["policy.npz", "predictions.json"]],
    "targets": [["seed.bin"], ["targets.json"]],
    "score": [
        [
            "predictions.json",
            "targets.json",
            "training.json",
            "capture.npz",
            "policy.npz",
        ],
        ["summary.json", "proof.json"],
    ],
}
DEVICE = {"prompts", "train", "targets"}


def check_public(root, phases, private=None):
    expected = {k + ".sha256" for k in phases}
    if not expected and not root.exists():
        return
    if root.is_symlink() or {p.name for p in root.iterdir()} != expected:
        raise ValueError("Unexpected REED archive")
    for k in phases:
        seal = root / (k + ".sha256")
        if seal.is_symlink() or not seal.is_file():
            raise ValueError("Missing seal")
        lines = seal.read_bytes().decode("ascii").splitlines(keepends=True)
        for name, line in zip(PHASES[k][1], lines, strict=True):
            if not re.fullmatch(r"[a-f0-9]{64}  " + re.escape(name) + r"\n", line):
                raise ValueError("Wrong digest layout")
            if private is not None:
                src = private / name
                if src.is_symlink() or not src.is_file():
                    raise ValueError("Missing device output")
                with src.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if digest != line[:64]:
                    raise ValueError("Device verification failed")


def put(dest, name, data):
    with (dest / name).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)


def read(src, name):
    return json.loads((src / name).read_bytes())


def save(dest, name, data):
    import numpy as np

    if not data or any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Bad numeric record")
    with (dest / name).open("xb") as stream:
        np.savez(stream, **data)


def load(src, name):
    import numpy as np

    with np.load(src / name, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


def device(stage, src, dest):
    import rtm_repair_memodaydory_reed_device as dev

    secret = (src / "seed.bin").read_bytes()
    if stage == "prompts":
        put(dest, "prompts.json", dev.prompts(secret))
    elif stage == "train":
        put(
            dest,
            "training.json",
            {
                "roles": [row[2] for row in dev.roles(secret, True)],
                "calls": dev.calls(secret, True),
            },
        )
    elif stage == "targets":
        put(
            dest,
            "targets.json",
            {"roles": dev.roles(secret, False), "calls": dev.calls(secret, False)},
        )


def fit(cache, train):
    from rtm_repair_memodaydory_reed_read import NAMES, TASKS
    from rtm_repair_memodaydory_reed_read import fit as learn

    pred, arrays = learn(cache, train)
    if set(pred) != set(NAMES) or any(
        set(x) != set(TASKS)
        or any(len(y) != 64 or set(y) - set("01") for y in x.values())
        for x in pred.values()
    ):
        raise ValueError("Malformed predictions")
    return pred, arrays


def equal(left, right):
    return left.keys() == right.keys() and all(
        left[k].dtype == y.dtype
        and left[k].shape == y.shape
        and left[k].tobytes() == y.tobytes()
        for k, y in right.items()
    )


def run(stage, root, dest):
    stages = list(PHASES)
    if stage == "public":
        check_public(root, stages)
        print("REED format verified")
        return
    if dest.name != "reed-" + REGISTER[:9] or root.name != "rtm-dory2-" + dest.name:
        raise ValueError("Wrong registration")
    if stage == "verdict":
        from rtm_repair_memodaydory_reed_grade import flags

        check_public(root, stages, dest)
        proof = read(dest, "proof.json")
        if proof != {"sameGrade": True, "sameRead": True}:
            raise ValueError("Replay failed")
        for name, row in flags(read(dest, "summary.json")).items():
            if any(type(v) is not bool for v in row.values()):
                raise ValueError("Expected flags")
            print(name, "passed", *[k for k, v in row.items() if v])
        print("archive replay verified")
        return
    idx = stages.index(stage)
    check_public(root, stages[:idx], dest)
    if any((dest / file).exists() for k in stages[idx:] for file in PHASES[k][1]):
        raise ValueError("Refuse to overwrite a result or read a later stage")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("REED is CPU-only")
    # Use explicit allowlists. All eligible source records stay local.
    src = dest / ("inputs-" + stage)
    src.mkdir(mode=0o700)
    for name in PHASES[stage][0]:
        os.link(dest / name, src / name)
    if stage == "seed":
        with (dest / "seed.bin").open("xb") as out:
            out.write(os.urandom(32))
    elif stage in DEVICE:
        device(stage, src, dest)
    elif stage == "capture":
        from rtm_repair_memodaydory_reed_read import capture

        save(
            dest,
            "capture.npz",
            capture(dest.parent / "checkpoint", read(src, "prompts.json")),
        )
    elif stage == "fit":
        pred, raw = fit(load(src, "capture.npz"), read(src, "training.json"))
        save(dest, "policy.npz", raw)
        put(dest, "predictions.json", pred)
    elif stage == "score":
        from rtm_repair_memodaydory_reed_grade import grade

        put(
            dest,
            "summary.json",
            grade(read(src, "targets.json"), read(src, "predictions.json")),
        )
        predicted, raw = fit(load(src, "capture.npz"), read(src, "training.json"))
        proof = {
            "sameRead": predicted == read(src, "predictions.json")
            and equal(raw, load(src, "policy.npz")),
            "sameGrade": grade(read(src, "targets.json"), predicted)
            == read(dest, "summary.json"),
        }
        if not all(proof.values()):
            raise ArithmeticError("Restore failed")
        put(dest, "proof.json", proof)
    else:
        raise ValueError("Unexpected phase")
    print("completed", stage, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path.cwd())
