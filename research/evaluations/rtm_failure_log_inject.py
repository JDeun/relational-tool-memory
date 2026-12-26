"""Two-channel replay at the frozen last MLP of the fresh diagnostic prompts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_kernel as kernel
import rtm_failure_log_write as frozen
import torch

REG = "2dda86f90202cdc7e46df4c9687b434aafdc4213"
INPUT = "0187ea499c0fe2ff743f0ddfca5499995a4d2b5525720c1f374122a340db1fd6"
RUN = {"qwen": 5824, "gemma": 5825}
io = frozen.task.io


@torch.no_grad()
def measure(layer, inputs):
    center, e, r = kernel.writes(inputs)
    signals = np.stack(
        [center + e + r, center + e, center + r, np.broadcast_to(center, e.shape)]
    )
    # Test the same writes in a coordinate basis disconnected from the weights.
    perm = np.random.default_rng(582103).permutation(inputs.shape[-1])
    activations = []
    errors = []
    d = inputs.shape[-1]
    for x in (signals, signals[..., perm]):
        rows = torch.from_numpy(np.ascontiguousarray(x.reshape(-1, d)))
        raw = torch.cat([layer(a) for a in rows.split(64)])
        ids = np.arange(0, len(rows), 37)
        singles = torch.cat([layer(rows[i : i + 1]) for i in ids])
        delta = float((singles - raw[ids]).abs().max())
        if not torch.isfinite(raw).all() or delta > 1e-8:
            raise ArithmeticError("Batched replay differs")
        activations.append(raw.numpy().reshape(x.shape))
        errors.append(delta)
    f = kernel.features(inputs, *activations)
    if (np.linalg.norm(f[0], axis=(1, 2)) == 0).any():
        raise ValueError("No interaction at all")
    return {
        "projected": f,
        "perm": perm,
        "errors": np.array(errors),
        "corners": activations[0],
        "permuted": activations[1],
    }


def main(name, model, data, out):
    torch.set_num_threads(4)
    inputs = io.load(data, INPUT)
    if set(inputs) != {"qwen", "gemma", "calibration"}:
        raise ValueError("Unexpected input columns")
    layer, prefix = frozen.layer(name, model)
    before = [w._version for w in layer.parameters()]
    start = perf_counter()
    results = measure(layer, inputs[name])
    results["table"] = kernel.learn(inputs["calibration"], results["projected"])
    if before != [w._version for w in layer.parameters()]:
        raise RuntimeError("Changed parameters")
    dest = out / f"rtm-autoresearch-{RUN[name]}-failure-log-inject-{name}.json"
    out.mkdir(exist_ok=True, parents=True)
    io.save(
        dest,
        {
            "run": RUN[name],
            "name": name,
            "registration": REG,
            "source": INPUT,
            "seconds": perf_counter() - start,
            "model": frozen.FILES[name][2],
            "prefix": prefix,
            "arms": kernel.ARMS,
            "axes": "table=arm,tool,state; projected=feature arm,tool,state,corner; corners and permuted=joint/episode/relation/none,tool,state,coordinate; perm=input column permutation",
        },
        results,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        args.add_argument(key, type=Path)
    main(**vars(args.parse_args()))
