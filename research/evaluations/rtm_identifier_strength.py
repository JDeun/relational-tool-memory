"""R5859/60. Change a signed relation inside the actual frozen final block."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_context_bind as bind
import rtm_identifier_filter as history
import torch

io = bind.io
LOCKS = {
    "qwen": "dd41d2397cf5f15976cb0294695283e95ab351f91a5c942f7a84601b4fa7344b",
    "gemma": "0266ea1eabfad64e6e39ea73af209192d890a569c1ecc3ea7335b146ce158987",
}
RUN = {"qwen": 5859, "gemma": 5860}
REG = "82f5403c112526453f39d3d43b2f6a96e61224c3"
TEXT = "e27feb5c953ba9849c984d299ed2891eba841fe7de24807c1876e3338f475278"


def inputs(v, s):
    x = v["mlpInput"].astype(np.float64)
    e, r = v["e"], v["r"] * s
    return np.stack([x + e + r, x + e - r, x + r, x - r])


def cross(h):
    a, b, c, d = h.astype(np.float64)
    return (a - b) - (c - d)


@torch.no_grad()
def run(name, model, data, out):
    torch.set_num_threads(4)
    meta = json.loads(data.read_text())
    v = io.load(data, LOCKS[name])
    x = io.load(data.with_name("rtm-autoresearch-5853-identifier-text.json"), TEXT)
    if meta["name"] != name or meta["source"] != TEXT or meta["ordinary"] != [6, 0]:
        raise ValueError("Unexpected identifier pass")
    dest = out / f"rtm-autoresearch-{RUN[name]}-identifier-strength-{name}.json"
    out.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = bind.read.reader(name, model, out)
    if (
        revision != meta["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Unverified checkpoint")
    before = bind.read.ordinary(net, tok)
    versions = [p._version for p in net.parameters()]
    start = perf_counter()

    def replay(s):
        return bind.forward_tail(net, v, inputs(v, s), name)

    full = np.stack([v["h"][1], v["badH"][1], v["h"][3], v["badH"][3]])
    ref = replay(1).numpy()
    np.testing.assert_allclose(ref, full, atol=0.001, rtol=0)
    error = float(abs(ref - full).max())
    neg = replay(-1).numpy()
    np.testing.assert_array_equal(neg, ref[[1, 0, 3, 2]])
    np.testing.assert_array_equal(cross(replay(0).numpy()), 0.0)
    grid = history.grid()
    dist = history.posterior(grid)
    strength = 1 - 2 * dist["q"]
    values = []
    for i, s in enumerate(strength):
        result = replay(s)
        if i == 0:
            logits = bind.logits(
                net, result, meta["question"]["tokenIds"], meta["question"]["softcap"]
            )
            indices, errors = bind.live(
                net,
                tok,
                x["prompts"],
                inputs(v, s),
                logits,
                meta["question"]["tokenIds"],
            )
        values.append(cross(result.numpy()))
        if i % 8 == 7:
            print("rows", i + 1, "histories", flush=True)
    delta = np.stack(values)
    odd = float(np.max(abs(delta + delta[::-1])))
    if odd > 0.001 or not np.isfinite(delta).all():
        raise ArithmeticError("Non-odd signed response")
    np.testing.assert_array_equal(replay(1).numpy(), ref)
    after = bind.read.ordinary(net, tok)
    if (
        len(before) != 6
        or not torch.isfinite(before).all()
        or not torch.equal(before, after)
        or versions != [p._version for p in net.parameters()]
    ):
        raise ArithmeticError("Checkpoint changed")
    seconds = perf_counter() - start
    # Save held and dev rows as FP32 differences, keeping the endpoints FP64.
    saved = delta.astype(np.float32)
    rounding = float(abs(saved.astype(float) - delta).max())
    if rounding > 0.0001:
        raise ArithmeticError("Storage precision")
    io.save(
        dest,
        {
            "run": RUN[name],
            "registration": REG,
            "source": LOCKS[name],
            "name": name,
            "revision": revision,
            "mapped": mapped,
            "seconds": seconds,
            "ordinary": [6, 0],
            "restored": 0,
            "liveIndices": indices,
            "liveError": errors,
            "odd": odd,
            "replayError": error,
            "rounding": rounding,
            "axes": "delta = history, shuffled question, hidden. endpoint = cross at full positive strength.",
        },
        {
            **dist,
            "history": grid,
            "strength": strength,
            "delta": saved,
            "endpoint": cross(ref),
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
