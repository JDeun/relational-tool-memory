"""Cross calibration and key routing on a new CPython source split."""

import json
import sys
import zlib

import numpy as np
import switch_fresh
import torch
from switch_episodes import build
from switch_slots import Centered, readers
from switch_trial import decode, encode, fit, native, study


def run(views, train, held, seed):
    shared, slots, unseen = views
    primary = study(Centered(slots), train, held, seed)
    x, _, _, q, _ = held
    query = np.repeat(q[:, None, :], 4, axis=1)
    preds = {}
    for name, r in [
        ("shared", shared),
        ("shared_center", Centered(shared)),
        ("slots", slots),
    ]:
        net, state = fit(r, train, seed + 1, False)
        z = encode(net, x)
        preds[name] = {
            "state": state,
            "memory": z,
            "natural": decode(r, z, query),
            "hook": decode(r, z, query, hook=True),
        }
    z = primary["inside"]["memory"]
    preds["unseen"] = {
        "natural": decode(Centered(unseen), z, query),
        "hook": decode(Centered(unseen), z, query, hook=True),
    }
    return {"train": train[-1], "held": held[-1], "results": primary, "ablation": preds}


def main(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    shared, slots, unseen, info = readers(tag)
    blocks = switch_fresh.catalogue()
    out = {
        "reader": info,
        "corpus": switch_fresh.manifests(),
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
    }
    for label, evaluation, seed in (("a", "c", 490401001), ("b", "d", 490501001)):
        rng = np.random.default_rng(seed)
        train = build(rng, blocks[label], 96)
        held = build(rng, blocks[evaluation], 80)
        out[label] = run((shared, slots, unseen), train, held, seed)
    print(json.dumps(out, default=native, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1])
