"""R8411/12. Encode the request before any order data are available."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memotwoswap_data as src
import torch
from rtm_repair_memotwoacct_collect import collect

REVISIONS = (
    "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "433813a669639fd7eaa83155828e9000ed357d53",
)


def capture(net, tok, parts, device):
    data = collect(net, tok, parts, device)
    print("requests", len(parts), flush=True)
    # A causal request may encode order in its representation of the second event.
    # Collect a separate, position-independent view of each span as well.
    lines, index = np.unique(parts[:, :3].ravel(), return_inverse=True)
    if lines[0] != "":
        raise ValueError("Expected standalone controls")
    isolated = np.full((len(lines) - 1, 4), "", dtype=lines.dtype)
    isolated[:, 3] = lines[1:]
    aux = collect(net, tok, isolated, device)
    one = aux["means"][:, 3]
    data.update(
        single=np.vstack([np.zeros_like(one[:1]), one]),
        index=index.reshape(-1, 3),
        singleTokens=aux["tokens"],
    )
    print("standalone", len(one), flush=True)
    return data


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8411 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8410, "data").name, src.PINS[8410])
    if set(d) != {"extra", "test", "ordinary", "mirror", "fold", "extraSign"}:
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
    parts = np.concatenate([d[k] for k in ("extra", "test", "ordinary")])
    raw = capture(net, tok, parts, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Invalid capture")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8410]],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Additional negatives, test, ordinary. Full request means, raw last position, pre-edit top token, isolated event and query bank with empty span at index zero. Tokens padded with -1 for storage only.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
