"""R1110. Transfer only the conditional time distribution of each cause."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_task as task
import torch

study, b, digest = task.study, task.b, task.digest
PATH = study.evaluate.replay.archive(1110)
LOCK = "c295976798898bf73b1968f4e285ad95cd77c11525c2cca6d040a6693f13a090"


def sources():
    old, new = b.fresh.read(study.PATH), b.fresh.read(task.PATH)
    assert digest(old) == task.LOCK and digest(new) == LOCK
    return old, new


def transfer(weights):
    prior, _ = study.prior.components()
    shape = np.asarray(weights)[1:].reshape(4, 2)
    rate = prior[1:].reshape(4, 2).sum(0)
    adjusted = shape / shape.sum(0) * rate
    np.testing.assert_allclose(adjusted.sum(0), rate, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        adjusted / adjusted.sum(0), shape / shape.sum(0), rtol=0, atol=1e-15
    )
    return np.r_[prior[0], adjusted.ravel()].tolist()


def prepare(folder):
    mix = {"legacy": study.prior.components()[0].tolist()}
    for name, doc in zip(("prior", "task"), sources(), strict=True):
        weights = doc["fit"]["mixtures"]
        np.testing.assert_allclose(
            transfer(weights["cause"]), mix["legacy"], atol=1e-15, rtol=0
        )
        for k in ("timing", "joint"):
            mix[name + "_" + k] = transfer(weights[k])
    return study.infer(
        folder, {"run": 1110, "mixtures": mix, "sources": [task.LOCK, LOCK]}, 1110
    )


def report(folder, key):
    record = b.fresh.read(PATH)
    assert digest(record) == key and record == prepare(folder)
    old, new = sources()
    return study.compare(folder, record, key, earlier=old, supervised=new)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock", action="store_true")
    group.add_argument("--digest")
    args = parser.parse_args()
    if args.lock:
        assert not PATH.exists()
        doc = prepare(args.folder)
        b.fresh.write(PATH, doc)
        print(digest(doc), doc["legacyError"])
    else:
        b.decoder.print_report(report(args.folder, args.digest))
