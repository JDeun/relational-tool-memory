"""R8423/24. Encode the request before any order data are available."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memotwoend_data as src
import torch
from rtm_repair_memotwoacct_collect import collect

REVISIONS = (
    "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "433813a669639fd7eaa83155828e9000ed357d53",
)


def capture(net, tok, d, device):
    def encode(lines):
        parts = np.full((len(lines), 4), "", dtype=lines.dtype)
        parts[:, 3] = lines
        return collect(net, tok, parts, device)

    x = encode(d["bank"])
    print("action views", len(d["bank"]), flush=True)
    return {k: x[k] for k in ("last", "tokens", "depth")} | {"mean": x["means"][:, 3]}


def timing(net, tok, prior, device):
    ix = prior["index"][336:]
    selected = [ix[:, 0], np.concatenate((ix[prior["quoted"][336:], 1], ix[:, 2]))]
    times = np.zeros((2, 2))
    cost = np.zeros((2, 2), dtype=np.int64)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for trial, order in enumerate(((0, 1), (1, 0))):
        for arm in order:
            lines = prior["bank"][selected[arm]]
            parts = np.full((len(lines), 4), "", dtype=lines.dtype)
            parts[:, 3] = lines
            sync()
            start = perf_counter()
            feats = collect(net, tok, parts, device)
            sync()
            times[trial, arm] = perf_counter() - start
            cost[arm] = len(lines), np.count_nonzero(feats["tokens"] >= 0)
            print(trial, arm, cost[arm], times[trial, arm], flush=True)
    return {"encodingSeconds": times, "encodingCost": cost}


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8423 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8422, "data").name, src.PINS[8422])
    if set(d) != {"bank", "index", "quoted", "trainKind"}:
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
    prior = src.io.load(
        root / "rtm-autoresearch-8416-prefix-repair-memotwoquote-data.json",
        src.PINS[8416],
    )
    raw.update(timing(net, tok, prior, device))
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Invalid capture")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8422], src.PINS[8416]],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Action views at depth one third. Timings in seconds for two warmed uncached R8416 passes of full and split encoding only, reversed order. Costs list sequences and input tokens.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
