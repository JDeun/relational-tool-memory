"""R8635/36. Time bounded reuse and validate actual native edits under new receipts."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaymirror_data as data
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, make_tail, validate
from rtm_repair_memodaymirror_clock import benchmark, repairs
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayselect_clock import _linear_pair


@torch.no_grad()
def capture(tail, tok, public, ep, name, device):
    a, lines = live.collect(tail, tok, public["marked"], device)
    b, other_lines = live.collect(tail, tok, public["other"], device)
    general, _ = live.collect(tail, tok, public["general"], device)
    out = {
        "off": asarray(a["logits"]),
        "h": asarray(a["h"]),
        "otherH": asarray(b["h"]),
        "final": asarray(a["final"]),
        "otherFinal": asarray(b["final"]),
    }
    pos = torch.arange(120, device=device)
    p, o = pos * 256 // 120, pos % 32
    test = torch.as_tensor(ep["test"], device=device)

    def get(key):
        return torch.as_tensor(ep[name + "_" + key], device=device)

    rows = []
    for j, seed in enumerate(data.SEEDS):
        w = {
            "rank": get("learned")[j, 0],
            "mean": get("finalMean"),
            "linearF": get("linearF_v")[j],
            "internal": get("internal_v")[j],
        }
        margin, logits, delta, _ = rank.steer(tail, a, b, w["rank"])
        linear = _linear_pair(a["final"], b["final"], w, {"final": w["mean"]})
        values = scope.all_days(tail, a, w["internal"], "internal")
        chosen = scope.lookup(margin[p], test[o])
        edit = scope.rms(a["h"][p]) * w["internal"][chosen]
        observed = []
        for texts, change, expected in (
            (lines, delta[0, p], logits[0, p]),
            (other_lines, delta[1, p], logits[1, p]),
            (lines, edit, values[p, chosen]),
        ):
            native, _ = validate(tail, texts, p, change, expected, False)
            observed.append(asarray(native))
        result = {
            "margin": asarray(margin),
            "logits": asarray(logits),
            "delta": asarray(delta),
            "linear": asarray(linear),
            "values": asarray(values),
            "live": np.stack(observed),
            "general": live.general(
                tail, tok, public["general"], device, general, edit
            ),
        }
        print("meter", seed, flush=True)
        result.update(benchmark(tail, tok, public, ep, w, device))
        print("receipts", seed, flush=True)
        result.update(repairs(tail, tok, public, ep, w, device))
        rows.append(result)
    out.update({k: np.stack([row[k] for row in rows]) for k in rows[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8635 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8633, "data"), (8634, "extra"))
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
            "sources": [data.PINS[8633], data.PINS[8634]],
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
            "targets": [],
            "steps": 0,
            "batch": 8,
            "timed": data.ARMS[:4],
            "arms": data.ARMS,
            "versions": ["clean", "wrong", "restored"],
            "warmups": 4,
            "layout": "Cold start per block. Independent arms, first arrivals only. SQL refreshed on hits. Hot receipt replay excluded from timing. Per-seed counter readings in mJ.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
