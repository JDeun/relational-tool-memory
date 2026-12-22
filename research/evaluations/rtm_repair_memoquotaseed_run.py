"""R8072–73. Reuse a frozen backbone across the six preregistered fits."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memoquotaseed_data as p
from rtm_repair_memoquotaact_run import experiment, run
from rtm_repair_memoquotanear_run import positions
from rtm_repair_memoquotapair_layer import Memory


def fingerprint(model):
    h = hashlib.sha256()
    for name, w in sorted(model.state_dict().items()):
        v = w.detach().cpu().contiguous().numpy()
        h.update(repr((name, v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return np.frombuffer(h.hexdigest().encode("ascii"), np.uint8)


def collect(net, tok, view, device, memory_type, placement, *, seed):
    if tuple(view["seeds"]) != tuple(seed) or tuple(seed) != p.SEEDS:
        raise ValueError("Invalid paired seed list")
    results = []
    for s in seed:
        for schedule in ("randomSteps", "steps"):
            print("paired fit", s, schedule, flush=True)
            hashes = []

            def initialize(width, hashes=hashes):
                mem = memory_type(width)
                hashes.append(fingerprint(mem))
                return mem

            x = experiment(
                net,
                tok,
                {**view, "steps": view[schedule]},
                device,
                initialize,
                placement,
                seed=s,
            )
            if len(hashes) != 2 or not np.array_equal(*hashes):
                raise ValueError("Unmatched initial parameters")
            results.append({**x, "initial": np.stack(hashes)})
    raw = {
        k: np.stack([x[k] for x in results]).reshape((len(seed), 2) + v.shape)
        for k, v in results[0].items()
    }
    np.testing.assert_array_equal(raw["initial"][:, 0], raw["initial"][:, 1])
    if len(np.unique(raw["initial"][:, 0, 0], axis=0)) != len(seed):
        raise ValueError("Initialization did not change")
    return {**raw, "seeds": view["seeds"]}


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        source=p,
        base=8071,
        memory_type=Memory,
        placement=positions,
        collect=collect,
    )
