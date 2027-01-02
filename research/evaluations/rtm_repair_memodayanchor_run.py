"""R8527/28. Compare raw text, role markers and same-query role contrasts."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayanchor_data as data
import rtm_repair_memodaycontext_layer as layer
import torch
from rtm_repair_memodaycontext_run import capture as fit_view
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaypair_run import REVISIONS, clock


def inputs(public, kind):
    if kind not in data.PATHS:
        raise ValueError("Unknown policy view")
    marked = kind != "raw"
    view = {
        "trainPrompts": public["trainMarked" if marked else "trainPrompts"],
        "prompts": public["marked" if marked else "prompts"],
        "general": public["general"],
    }
    opposite = (
        np.concatenate([public["trainOpposite"], public["opposite"]])
        if kind == "contrast"
        else None
    )
    return view, opposite


def capture(tail, tok, public, episodes, device):
    row = torch.arange(120, device=device)
    sample = (row * 256 // 120) * 32 + row % 32
    fits = []
    for kind in data.PATHS:
        print("view", kind, flush=True)
        view, opposite = inputs(public, kind)
        fits.append(
            fit_view(
                tail, tok, view, episodes, device, opposite=opposite, sample=sample
            )
        )
    return {k: np.stack([fit[k] for fit in fits]) for k in fits[0]}


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8527 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8525, "data"), (8526, "extra"))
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
    raw = capture(tail, tok, public, episodes, device)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8525], data.PINS[8526]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seeds": data.SEEDS,
            "fitted": layer.PATHS,
            "steps": layer.STEPS,
            "batch": layer.BATCH,
            "arms": data.ARMS[:3] + data.ARMS[9:],
            "paths": data.PATHS,
            "layout": "All fields have leading path raw, marked, contrast. The last uses current minus reversed-role features to compute the gate, then writes only on the marked request. Unpadded train then test text features. Raw gate scores, train losses, fit seconds, learned parameters, seed by arm by prompt by order by day logits. Wrong receipt, restored, 120 native interventions per site and disabled/forced general probes per seed.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
