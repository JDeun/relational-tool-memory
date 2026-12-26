"""COVE stage boundaries. Only the isolated device process opens the random draw."""

import hashlib
import json
import os
import sys
from pathlib import Path


def read(root, name):
    return json.loads((root / (name + ".json")).read_text())


def emit(root, name, data):
    with (root / (name + ".json")).open("x") as out:
        json.dump(
            data,
            out,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        out.write("\n")


def verify(root, stage, name):
    rows = (root / (stage + ".sha256")).read_text().splitlines()
    files = {stage + ".npz", stage + ".json", name + ".json"}
    hashes = {f: h for h, f in (row.split() for row in rows)}
    path = root / (name + ".json")
    if (
        len(rows) != len(files)
        or hashes.keys() != files
        or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]
    ):
        raise ValueError("Incorrect sealed decision file")


def visits(choices):
    from rtm_repair_memodaydory_cove_grade import ARMS, SEEDS

    if set(choices) != set(SEEDS):
        raise ValueError("Missing seed")
    actions = [set() for _ in range(128)]
    for arms in choices.values():
        if set(arms) != set(ARMS):
            raise ValueError("Missing arm")
        for seq in arms.values():
            if type(seq) != str or len(seq) != 6144 or set(seq) - set("01234"):
                raise ValueError("Invalid choices")
            for j, k in enumerate(seq):
                if k != "4":
                    actions[j // 48].add(k)
    return actions


def observations(choices, probes):
    if len(probes) != 128:
        raise ValueError("Malformed validation panel")
    for todo, row in zip(visits(choices), probes, strict=True):
        if set(row) != todo or any(
            len(x) != 2 or not set(x) <= {0, 1} for x in row.values()
        ):
            raise ValueError("Observation outside selected calls")


def indices(train):
    start = 0 if train else 8
    return [(t, i) for t in range(start, start + 8) for i in range(16)]


def collect(stage, src, dest):
    # A phase can only see its own archive, its prerequisites and the device secret.
    if stage == "seed":
        with (dest / "seed.bin").open("xb") as out:
            out.write(os.urandom(32))
        return
    import rtm_repair_memodaydory_cove_device as dev

    secret = (dest / "seed.bin").read_bytes()
    if (
        len(secret) != 32
        or (src / "seed.sha256").read_text()
        != hashlib.sha256(secret).hexdigest() + "  seed.bin\n"
    ):
        raise ValueError("Unexpected draw")
    if stage == "history":
        emit(dest, "prompts", dev.prompts())
        emit(
            dest,
            "history",
            {
                s: [dev.history(secret, *x) for x in indices(s == "train")]
                for s in ("train", "validation")
            },
        )
    elif stage == "branches":
        emit(
            dest,
            stage,
            [[dev.probe(secret, *x, k) for k in range(4)] for x in indices(True)],
        )
    elif stage == "train":
        records = [dev.truth(secret, *x) for x in indices(True)]
        # Only training supervision. Validation templates are never indexed here.
        roles = [
            [j % 2, (j % 2) ^ int(j % 6 not in (2, 3))]
            for _ in range(8)
            for j in range(12)
        ]
        emit(dest, stage, {"latent": records, "roles": roles})
    elif stage == "probes":
        verify(src, "policy", "choices")
        choices = read(src, "choices")
        selected = [
            {k: dev.probe(secret, *x, int(k)) for k in sorted(todo)}
            for x, todo in zip(indices(False), visits(choices), strict=True)
        ]
        observations(choices, selected)
        emit(dest, stage, selected)
    elif stage == "targets":
        verify(src, "policy", "choices")
        verify(src, "forecast", "predictions")
        emit(dest, stage, [dev.truth(secret, *x) for x in indices(False)])
    else:
        raise ValueError("Unexpected device stage")


if __name__ == "__main__":
    collect(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
