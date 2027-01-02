"""R8595/96. Change only whether opposite roles can share one forward."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaypack_data as data
import torch
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaypack_clock import benchmark
from rtm_repair_memodaypair_run import REVISIONS, clock


@torch.no_grad()
def capture(tail, tok, public, episodes, name, device):
    def weight(k):
        return torch.as_tensor(episodes[name + "_" + k], device=device)

    both = {k: weight(k) for k in ("rank", "linearF", "internal")}
    means = {"final": weight("finalMean")}
    return benchmark(tail, tok, public, episodes, both, means, device)


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8595 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8593, "data"), (8594, "extra"))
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
    raw = capture(tail, tok, public, episodes, name, device)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8593], data.PINS[8594]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seed": 851811,
            "arms": data.ARMS,
            "schedule": 858404,
            "warmups": 4,
            "layout": "Four timed paths using both notices on all requests. Durations in wall and process ms, incremental and total PyTorch CUDA peak bytes. Actual calls exclude warmup except SQL probes. Grouped versus split length batching.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
