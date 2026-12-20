"""Reproduce the saved two-slot reference and measure RMS across all four logits."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_cross_read as run
import torch

REG = "64d2510f02a675775247fae56e34ab84c9fe2b0d"


def calibration(words, rms):
    if words.shape != (512, 4) or rms.shape != (5,) or not (rms > 0).all():
        raise ValueError("Invalid calibration")
    size = words.square().mean().sqrt().item()
    if not np.isfinite(size) or size <= 0:
        raise ValueError("Four outputs required")
    previous = words[:, (3, 0)].square().mean().sqrt().item()
    np.testing.assert_allclose(previous, rms[0], atol=1e-12, rtol=1e-12)
    return size, size / rms[1:]


def verify(meta, inputs):
    if (
        meta["registration"] != run.REG
        or meta["source"] != run.LOCK
        or meta["ordinary"] != [6, 0]
    ):
        raise ValueError("Invalid panel")
    if meta["weights"] != inputs[2] or meta["calibration"] != run.CALIBRATION:
        raise ValueError("Different checkpoints")


@torch.no_grad()
def inspect(name, model, p, out):
    gemma = name == "gemma"
    tag = run.basename(name)
    parent = out / (tag + ".json")
    ref = json.loads(parent.read_text())
    data = run.read_inputs(p)
    verify(ref, data)
    x, w, _, legacy, target = data
    reader, net, _, revision = (
        run.gemma_reader(model, out) if gemma else run.qwen_reader(model)
    )
    assert revision == ref["revision"]
    ordinary = reader.ordinary if gemma else reader.base.net.ordinary
    before = ordinary().clone()
    assert len(before) == 6 and before.isfinite().all()
    rms, scaled = run.calibrate(net, gemma)
    for a, b in ((rms, ref["rms"]), (scaled, ref["scale"])):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
    z = torch.from_numpy(
        np.random.default_rng(run.CALIBRATION).normal(0, 0.1, (512, 8, 2))
    )
    words = net.legacy(z) if gemma else net.read(z)[0]
    size, scale = calibration(words, rms)
    probe = x[:, np.linspace(0, x.shape[1] - 1, 8, dtype=int)].reshape(-1, 2, 8)
    errors = []
    for k, a in enumerate(w):
        err = run.sample(reader, net, gemma, probe, scale, a, legacy, target[k])
        if gemma:
            for i, key in enumerate(run.KINDS[:3]):
                err[key + "Scaled"] = float(scale[i] * err[key])
            # audit reports max off across three views. This is a conservative bound.
            err["offScaledBound"] = float(max(scale[:3]) * err["maxOff"])
            assert err["offScaledBound"] < 1e-10 and max(err.values()) < 1e-8
        errors.append(err)
        print("probe", k, max(err.values()), flush=True)
    assert torch.equal(before, ordinary())
    result = {
        "registration": REG,
        "run": run.RUN[name],
        "source": run.sha(parent),
        "scale": scale.tolist(),
        "rms": size,
        "errors": errors,
        "ordinary": [6, 0],
        "twoSlot": float(rms[0]),
        "input": run.LOCK,
        "revision": revision,
    }
    dest = out / (tag + "-calibration.json")
    if not dest.exists():
        with dest.open("x") as fp:
            json.dump(
                result, fp, sort_keys=True, allow_nan=False, separators=(",", ":")
            )
            fp.write("\n")
    assert json.loads(dest.read_text()) == result
    print(dest.name, run.sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=run.RUN)
    for k in ("model", "source", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    inspect(args.name, args.model, args.source, args.out)
