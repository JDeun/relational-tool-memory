"""LUFF device stages. Every stage must see the exact preceding public seals.

Only file digests and the final Boolean hypothesis checks can be reported.
The archive itself is built from the research branch, never from the device.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

REGISTER = "0c5a6d2bbc2119c320e357b1280c1bb5f6c61d89"
PHASES = {
    "seed": [[], ["seed.bin"]],
    "prompts": [["seed.bin"], ["prompts.json", "history.json"]],
    "train": [["seed.bin", "prompts.json", "history.json"], ["training.json"]],
    "capture": [
        ["prompts.json", "history.json", "training.json"],
        ["capture.npz", "states.json"],
    ],
    "fit": [
        ["training.json", "capture.npz"],
        ["policy.npz", "predictions.json", "reads.json"],
    ],
    "probes": [["seed.bin", "prompts.json", "history.json"], ["probes.json"]],
    "targets": [["seed.bin", "prompts.json", "history.json"], ["targets.json"]],
    "score": [
        [
            "predictions.json",
            "targets.json",
            "training.json",
            "capture.npz",
            "policy.npz",
            "reads.json",
            "states.json",
            "probes.json",
        ],
        ["summary.json", "proof.json"],
    ],
}
DEVICE = {"prompts", "train", "probes", "targets"}


def check_public(root, phases, private=None):
    expected = {k + ".sha256" for k in phases}
    if not expected and not root.exists():
        return
    if root.is_symlink() or {p.name for p in root.iterdir()} != expected:
        raise ValueError("Unexpected LUFF archive")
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


STATE_FLAGS = {
    "generalIdentity",
    "baselineStates",
    "restoredStates",
    "reappliedStates",
    "correctionStatesChanged",
    "lastTokenMovedAll",
    "oppositeStates",
    "otherToolsSame",
}
READ_FLAGS = {
    "oppositeRead",
    "restoredRead",
    "reappliedRead",
    "baselineRead",
    "correctionScoreChanged",
    "correctionDecisionChanged",
}


def device(stage, src, dest):
    from rtm_repair_memodaydory_luff_device import build

    seed = (src / "seed.bin").read_bytes()
    if stage == "prompts":
        train = build(seed, True, "visible")
        val = build(seed, False, "visible")
        if train[2] is not None or val[2] is not None:
            raise ValueError("Unexpected targets")
        put(dest, "prompts.json", train[0] + val[0])
        put(dest, "history.json", [train[1], val[1]])
        return
    training = stage == "train"
    which = 0 if training else 1
    prompts, history, targets = build(
        seed, training, "probes" if stage == "probes" else "targets"
    )
    if (
        prompts != read(src, "prompts.json")[512 * which : 512 * (which + 1)]
        or history != read(src, "history.json")[which]
    ):
        raise ValueError("Rendering changed between stages")
    if training:
        put(dest, "training.json", {"calls": targets["calls"]})
    else:
        put(dest, stage + ".json", targets)


def checked(bits, expected):
    if set(bits) != expected or any(type(v) is not bool for v in bits.values()):
        raise ValueError("Unexpected audit schema")
    return bits


def fit(cache, train):
    from rtm_repair_memodaydory_luff_fit import fit as learn
    from rtm_repair_memodaydory_luff_grade import ARMS

    pred, arrays, proof = learn(cache, train)
    if set(pred) != set(ARMS) or any(
        set(v) != {"ask", "bits", "flip", "prior", "weak", "role"}
        or any(len(x) != 512 or set(x) - set("01") for x in v.values())
        for v in pred.values()
    ):
        raise ValueError("Malformed predictions")
    return pred, arrays, checked(proof, READ_FLAGS)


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
        print("LUFF format verified")
        return
    if dest.name != "luff-" + REGISTER[:9] or root.name != "rtm-dory2-" + dest.name:
        raise ValueError("Wrong registration")
    if stage == "verdict":
        from rtm_repair_memodaydory_luff_grade import flags

        check_public(root, stages, dest)
        proof = read(dest, "proof.json")
        if proof != {"sameGrade": True, "sameRead": True}:
            raise ValueError("Replay failed")
        gates = flags(read(dest, "summary.json"))
        gates.update(checked(read(dest, "reads.json"), READ_FLAGS))
        gates.update(checked(read(dest, "states.json"), STATE_FLAGS))
        if any(type(v) is not bool for v in gates.values()):
            raise ValueError("Expected flags")
        for k, v in sorted(gates.items()):
            print(k, "PASS" if v else "FAIL")
        print("archive replay verified")
        return
    idx = stages.index(stage)
    check_public(root, stages[:idx], dest)
    if any((dest / file).exists() for k in stages[idx:] for file in PHASES[k][1]):
        raise ValueError("Refuse to overwrite a result or read a later stage")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("LUFF is CPU-only")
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
        from rtm_repair_memodaydory_luff_read import capture

        cache, proof = capture(
            dest.parent / "checkpoint",
            read(src, "prompts.json"),
            read(src, "history.json"),
            read(src, "training.json"),
        )
        save(dest, "capture.npz", cache)
        put(dest, "states.json", checked(proof, STATE_FLAGS))
    elif stage == "fit":
        pred, raw, proof = fit(load(src, "capture.npz"), read(src, "training.json"))
        save(dest, "policy.npz", raw)
        put(dest, "predictions.json", pred)
        put(dest, "reads.json", proof)
    elif stage == "score":
        from rtm_repair_memodaydory_luff_grade import grade

        put(
            dest,
            "summary.json",
            grade(
                read(src, "targets.json"),
                read(src, "probes.json"),
                read(src, "predictions.json"),
            ),
        )
        predicted, raw, repeated = fit(
            load(src, "capture.npz"), read(src, "training.json")
        )
        proof = {
            "sameRead": repeated == read(src, "reads.json")
            and predicted == read(src, "predictions.json")
            and equal(raw, load(src, "policy.npz")),
            "sameGrade": grade(
                read(src, "targets.json"), read(src, "probes.json"), predicted
            )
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
