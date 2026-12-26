"""SPAR device stages. Every stage must see the exact preceding public seals.

Only file digests and the final Boolean hypothesis checks can be reported.
The archive itself is built from the research branch, never from the device.
"""

import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REGISTER = "9da03f0fe0607a6ca350fed49b7d2c1a5b7b4148"
PHASES = {
    "seed": [[], ["seed.bin"]],
    "prompts": [["seed.bin"], ["prompts.json"]],
    "traincalls": [["seed.bin"], ["traincalls.json"]],
    "train": [["seed.bin", "traincalls.json"], ["training.json"]],
    "capture": [["prompts.json"], ["capture.npz"]],
    "fit": [["training.json", "capture.npz"], ["policy.npz", "predictions.json"]],
    "testcalls": [["seed.bin"], ["testcalls.json"]],
    "targets": [["seed.bin", "testcalls.json"], ["targets.json"]],
    "score": [["targets.json", "predictions.json"], ["summary.json"]],
    "replay": [
        [
            "training.json",
            "capture.npz",
            "policy.npz",
            "predictions.json",
            "targets.json",
            "summary.json",
        ],
        ["proof.json"],
    ],
}
DEVICE = {"prompts", "traincalls", "train", "testcalls", "targets"}


def check_public(root, phases, private=None):
    expected = {k + ".sha256" for k in phases}
    if not expected and not root.exists():
        return
    if root.is_symlink() or {p.name for p in root.iterdir()} != expected:
        raise ValueError("Unexpected SPAR archive")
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
    import rtm_repair_memodaydory_spar_device as dev

    secret = (src / "seed.bin").read_bytes()
    if stage == "prompts":
        put(dest, "prompts.json", dev.prompts(secret))
    elif stage in ("traincalls", "testcalls"):
        put(dest, stage + ".json", dev.calls(secret, stage == "traincalls"))
    elif stage == "train":
        put(
            dest,
            "training.json",
            {
                "roles": [r[:3] for r in dev.roles(secret, True)],
                "calls": read(src, "traincalls.json"),
            },
        )
    elif stage == "targets":
        put(
            dest,
            "targets.json",
            {"roles": dev.roles(secret, False), "calls": read(src, "testcalls.json")},
        )
    else:
        raise ValueError("Unsupported generator phase")


def fit(cache, train):
    from rtm_repair_memodaydory_spar_policy import ARMS, TASKS
    from rtm_repair_memodaydory_spar_policy import fit as learn

    pred, arrays = learn(cache, train)
    if set(pred) != set(ARMS) or any(
        set(x) != set(TASKS)
        or any(len(y) != 256 or set(y) - set("01") for y in x.values())
        for x in pred.values()
    ):
        raise ValueError("Malformed predictions")
    return pred, arrays


def edited(train):
    changed = copy.deepcopy(train)
    for row in changed["calls"][:2]:
        a = row[1]
        if a[1] == a[2]:
            raise ValueError("Indistinguishable interventions")
        a[1], a[2] = a[2], a[1]
    return changed


def equal(left, right):
    return left.keys() == right.keys() and all(
        left[k].dtype == y.dtype
        and left[k].shape == y.shape
        and left[k].tobytes() == y.tobytes()
        for k, y in right.items()
    )


def replay(src, dest):
    import numpy as np
    from rtm_repair_memodaydory_spar_grade import grade

    cache = load(src, "capture.npz")
    train = read(src, "training.json")
    predicted = read(src, "predictions.json")
    original = load(src, "policy.npz")
    revision = edited(train)
    edited_pred, modified = fit(cache, revision)
    restored = edited(revision)
    if restored != train:
        raise ValueError("Broken rollback")
    prior, raw = fit(cache, restored)
    rerun, new = fit(cache, edited(restored))
    proof = {
        "generalIdentity": bool(
            cache["bypass"].shape == (8,) and cache["bypass"].all()
        ),
        "coefficientsChanged": not np.array_equal(
            original["alpha"][:, 0], modified["alpha"][:, 0]
        ),
        "restored": predicted == prior and equal(original, raw),
        "reapplied": edited_pred == rerun and equal(modified, new),
        "sameGrade": grade(read(src, "targets.json"), prior)
        == read(src, "summary.json"),
    }
    put(dest, "proof.json", proof)


def run(stage, root, dest):
    stages = list(PHASES)
    if stage == "public":
        check_public(root, stages)
        print("SPAR format verified")
        return
    if dest.name != "spar-" + REGISTER[:9] or root.name != "rtm-dory2-" + dest.name:
        raise ValueError("Wrong registration")
    if stage == "verdict":
        from rtm_repair_memodaydory_spar_grade import flags

        check_public(root, stages, dest)
        proof = read(dest, "proof.json")
        if proof.keys() != {
            "generalIdentity",
            "coefficientsChanged",
            "restored",
            "reapplied",
            "sameGrade",
        }:
            raise ValueError("Unknown test")
        for name, value in {**flags(read(dest, "summary.json")), **proof}.items():
            if type(value) is not bool:
                raise ValueError("Boolean result required")
            print(name, "PASS" if value else "FAIL")
        return
    idx = stages.index(stage)
    check_public(root, stages[:idx], dest)
    if any((dest / file).exists() for k in stages[idx:] for file in PHASES[k][1]):
        raise ValueError("Refuse to overwrite a result or read a later stage")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("SPAR is CPU-only")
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
        from rtm_repair_memodaydory_spar_capture import capture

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
        from rtm_repair_memodaydory_spar_grade import grade

        put(
            dest,
            "summary.json",
            grade(read(src, "targets.json"), read(src, "predictions.json")),
        )
    elif stage == "replay":
        replay(src, dest)
    else:
        raise ValueError("Unexpected phase")
    print("completed", stage, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path.cwd())
