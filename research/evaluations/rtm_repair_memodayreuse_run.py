"""R8555/56. Measure policy preparation, repeated reads and receipt corrections."""

import gc
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayreuse_data as data
import torch
from rtm_repair_memodayanchor_names import normalize
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaykeys_attention import KeyTail
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayprofile_front import Front
from rtm_repair_memodayprofile_run import Readers
from rtm_repair_memodayreuse_session import encode, session


@torch.no_grad()
def capture(tail, tok, public, episodes, name, device):
    if device != "cuda":
        raise ValueError("A CUDA capture is required")
    out = {
        "cost": np.empty((256, 4, 17, 2)),
        "peaks": np.empty((256, 4, 2)),
        "pred": np.empty((256, 4, 15), np.int64),
        "grid": np.empty((256, 4, 3, 32), np.int64),
        "sizes": np.empty((256, 4), np.int64),
        "off": np.empty(256, np.int64),
        "tables": np.empty((256, 8, 8), np.uint8),
        "choices": np.empty(256, np.uint8),
    }
    with ExitStack() as ctx:
        fronts = [
            ctx.enter_context(
                Front(public, {**episodes, "test_observed": episodes[key]})
            )
            for key in ("test_observed", "test_changed", "test_observed")
        ]
        roles = normalize(fronts[0].prompts[0], fronts[0].places[0])
        encode(tail, tok, roles, True, device)
        readers = Readers(tail, name, episodes, device)
        if gc.isenabled():
            gc.disable()
            ctx.callback(gc.enable)
        for i in range(-4, 256):
            p = i + 4 if i < 0 else i
            for arm in public["schedule"][p].tolist():
                times, peaks, pred, grid, size, off, table = session(
                    readers,
                    tok,
                    fronts,
                    episodes["versions"],
                    p,
                    public["orders"][p].tolist(),
                    arm,
                    device,
                )
                if i < 0:
                    continue
                for key, v in zip(
                    ("cost", "peaks", "pred", "grid", "sizes"),
                    (times, peaks, pred, grid, size),
                    strict=True,
                ):
                    out[key][p, arm] = v
                if arm == 1:
                    out["choices"][p] = table[0]
                elif arm == 2:
                    out["off"][p] = off
                elif arm == 3:
                    out["tables"][p] = table
            if i >= 0 and (i + 1) % 32 == 0:
                print(name, i + 1, "policies", flush=True)
        out["calls"] = np.array([f.calls for f in fronts])
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8555 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8553, "data"), (8554, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = KeyTail(net, make_tail(net, tok).ids.tolist())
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
            "sources": [data.PINS[8553], data.PINS[8554]],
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
            "versions": ["clean", "wrong", "restored"],
            "warmups": 4,
            "layout": "Rows in shown order. cost by arm and phase (encode, prepare, 15 calls) in wall ms and process CPU ms. peaks incremental and absolute CUDA bytes. Raw grid by prompt, method, version and order. State bytes count tensor payloads only. Tables are discarded after each policy. SQL count includes warmups.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
