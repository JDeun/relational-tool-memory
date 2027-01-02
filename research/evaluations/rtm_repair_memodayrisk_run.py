"""R8441/42. Fresh independent paths under the same frozen reader protocol."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaypair_data as prior
import rtm_repair_memodaypair_layer as layer
import rtm_repair_memodayrisk_data as src
import torch
from rtm_repair_memodaypair_run import REVISIONS
from rtm_repair_memodaytree_run import capture
from rtm_repair_memomatrix_tail import MultiTail, days_ids


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8441 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8440, "data").name, src.PINS[8440])
    if set(d) != {"a", "h", "item", "korean", "general", "prompts"}:
        raise ValueError("Unexpected input")
    archive = src.io.load(root / prior.file(8384 + j, name).name, src.PINS[8384 + j])
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    ids = days_ids(tok)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(MultiTail(net, ids), tok, d, device, archive)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8440], src.PINS[8384 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "arms": layer.PATHS,
            "layout": "Account by 192 possible distinct two-SKU paths by internal, external and direct frozen reader by day. No actual responses. Four-code order is first query, reply, second query, reply. Live checks on 120 sampled paths. Timing covers batches of hypothetical paths.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
