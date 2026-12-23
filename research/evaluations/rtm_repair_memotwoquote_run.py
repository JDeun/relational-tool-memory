"""R8417/18. Encode the request before any order data are available."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memotwoquote_data as src
import torch
from rtm_repair_memotwoacct_collect import collect

REVISIONS = (
    "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "433813a669639fd7eaa83155828e9000ed357d53",
)


def capture(net, tok, d, device):
    event = collect(net, tok, d["events"], device)
    print("order contexts", len(event["last"]), flush=True)
    parts = np.full((len(d["bank"]), 4), "", dtype=d["bank"].dtype)
    parts[:, 3] = d["bank"]
    actions = collect(net, tok, parts, device)
    print("action views", len(parts), flush=True)
    return {
        "event": event["means"][:, :3],
        "eventTokens": event["tokens"],
        "eventBounds": event["bounds"],
        "mean": actions["means"][:, 3],
        "last": actions["last"],
        "tokens": actions["tokens"],
        "depth": actions["depth"],
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8417 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8416, "data").name, src.PINS[8416])
    if set(d) != {"events", "mirror", "bank", "index", "quoted", "trainKind"}:
        raise ValueError("Unexpected request data")
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Changed checkpoint")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(net, tok, d, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Invalid capture")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8416]],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "First three event spans in context and action views encoded individually at depth one third. Token storage padded with -1.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
