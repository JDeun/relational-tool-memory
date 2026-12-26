"""R1108. Frozen unlabeled occurrence model on 384 development environments."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_evaluate as evaluate
import rtm_carry_prior as prior
import torch

b, digest = evaluate.b, evaluate.digest
PATH = evaluate.replay.archive(1108)
CREDIT = "80778fcf8654bcea04bf2b9801b9cca005e47e1a34ad724a31aa3806849f0f39"


def prepare(folder):
    return infer(folder, prior.learn(folder), 1108)


def infer(folder, fit, run):
    mix = np.array(list(fit["mixtures"].values()))
    parts = [prior.run(row, mix)[0] for row in prior.records(folder, 4, 16)]
    laws = np.stack(parts, axis=1).reshape(len(mix), 3, 128, 64, 3, 2)
    np.testing.assert_allclose(laws.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    inputs = b.fresh.read(prior.state.aligned.controls.bundle)
    assert digest(inputs) == prior.state.aligned.INPUT
    held = inputs["sets"][4:]
    assert all("y" not in row for row in held)
    old = np.array([r["x"] for r in held]).reshape(laws[0].shape)
    error = float(abs(old - laws[0]).max())
    assert error < 1e-10
    return {
        "run": run,
        "fit": fit,
        "legacyError": error,
        "input": digest(inputs),
        "predictions": {
            k: p[..., 1].sum(-1).tolist()
            for k, p in zip(fit["mixtures"], laws, strict=True)
        },
    }


def report(folder, key):
    record = b.fresh.read(PATH)
    assert digest(record) == key and record == prepare(folder)
    return compare(folder, record, key)


def compare(folder, record, key, *, earlier=None, supervised=None):
    previous = evaluate.previous
    old, carry, _, _ = previous.load(folder, False, previous.FIRST)
    controls = old | {
        k: v
        for k, v in carry.items()
        if not any(m in k for m in evaluate.replay.models)
    }
    for path, lock in (
        (evaluate.study.PATH, evaluate.LOCK),
        (evaluate.replay.archive(1106), CREDIT),
    ):
        doc = b.fresh.read(path)
        assert digest(doc) == lock
        assert not set(doc["predictions"]) & controls.keys()
        controls.update({k: np.array(v) for k, v in doc["predictions"].items()})
    prefix = "prior"
    if earlier:
        prefix = "task"
        assert earlier["run"] == 1108 and record["run"] in (1109, 1110)
        assert earlier["input"] == record["input"]
        controls.update(
            {
                f"prior_{k}": np.array(v)
                for k, v in earlier["predictions"].items()
                if k != "legacy"
            }
        )
    primary = "joint"
    if supervised:
        assert earlier and supervised["run"] == 1109 and record["run"] == 1110
        assert supervised["input"] == record["input"]
        controls.update(
            {
                f"task_{k}": np.array(p)
                for k, p in supervised["predictions"].items()
                if k != "legacy"
            }
        )
        prefix, primary = "shape", "prior_timing"
    methods = {
        f"{prefix}_{k}": np.array(p)
        for k, p in record["predictions"].items()
        if k != "legacy"
    }
    assert not methods.keys() & controls.keys()
    controls.update(methods)
    _, _, t, y, phase, novel = previous.direct.load()
    np.testing.assert_allclose(
        controls["removed"], record["predictions"]["legacy"], rtol=0, atol=1e-10
    )
    loss = {k: ((p - y) ** 2).mean((1, 2)) for k, p in controls.items()}
    rows = {}
    for name, p in methods.items():
        alternatives = {k: v for k, v in loss.items() if k != name}
        row = previous.direct.compare(
            p, controls["removed"], y, t, phase, novel, alternatives
        )
        for z in row["panels"].values():
            z["best"] = min(z["margins"], key=z["margins"].get)
        rows[name] = row
    return {
        "run": record["run"],
        "heldTargets": y.size,
        "newTargets": 0,
        "rows": rows,
        "forecasts": key,
        "pass": rows[prefix + "_" + primary]["pass"],
        "alternatives": len(controls) - 1,
    }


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
