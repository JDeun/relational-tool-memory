"""R8616/17. Veto low-value second views and meter the actual live decisions."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaystop_data as data
import torch
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaygain_run import capture
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodaystop_clock import THRESHOLD, benchmark, select


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8616 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8614, "data"), (8615, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = make_tail(net, tok)
    versions = [t._version for t in net.parameters()]

    def meter(*args):
        gain = dict(args[-1])
        for key in ("direct", "intercept"):
            gain[key] = torch.as_tensor(
                episodes[name + "_gain_" + key], device=device, dtype=torch.double
            )
        return benchmark(*args[:-1], gain)

    raw = capture(tail, tok, public, episodes, name, device, choose=select, meter=meter)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8614], data.PINS[8615]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seeds": data.SEEDS,
            "fitted": (),
            "threshold": THRESHOLD,
            "steps": 0,
            "batch": 8,
            "timed": data.TIMED,
            "arms": data.ARMS + data.AUX,
            "versions": ["clean", "wrong", "restored"],
            "warmups": 4,
            "layout": "Frozen R8601 coefficients. Collect single and dual alternatives offline, test actual selected dates and corrections, and rerun first-seed decisions without cached activations. Timed per-arm GPU mJ endpoints and span ns in four 64-request blocks. Only SQL and second-view counts include warmups.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
