"""R8534/35. Compare scalar and vector writes using one shared frozen capture."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaycontext_layer as layer
import rtm_repair_memodaycontext_run as baseline
import rtm_repair_memodaydual_data as data
import rtm_repair_memodaydual_layer as dual
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, make_tail
from rtm_repair_memodaypair_run import REVISIONS, clock


@torch.no_grad()
def capture(tail, tok, public, episodes, device):
    row = torch.arange(120, device=device)
    ix = (row * 256 // 120) * 32 + row % 32
    p, o = ix // 32, ix % 32
    view = {
        "trainPrompts": public["trainMarked"],
        "prompts": public["marked"],
        "general": public["general"],
    }
    other = np.concatenate([public["trainOpposite"], public["opposite"]])
    tensors = baseline.collect_view(tail, tok, view, device, other)
    out = baseline.fit_scalar(tail, tok, view, episodes, device, tensors, ix)
    a, rec, lines, base, features = tensors
    for k in ("h", "final"):
        out["marked_" + k] = asarray(torch.cat((a[k], rec[k])))
    x, xt = layer.centered(features["h"][:128], features["h"]).split((128, 256))
    train, y, test, wrong, restored = (
        torch.as_tensor(episodes[k], dtype=torch.long, device=device)
        for k in ("train", "trainY", "test", "wrong", "restored")
    )
    result = []
    for j, seed in enumerate(data.SEEDS):
        trace = {}
        curves, times, counts, directions, checks, norms, mains = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for path in data.PATHS:
            start = clock(device)
            net, loss = dual.fit(seed, path, tail, a, x, train, y)
            times.append(clock(device) - start)
            counts.append(sum(t.numel() for t in net.parameters()))
            curves.append(asarray(loss))
            for key, v in net.state_dict().items():
                out[f"j{j}_{path}_" + key.replace(".", "_")] = asarray(v)
            direction = net.direction(xt)
            directions.append(asarray(direction))
            extra = (wrong, restored) if path == "internal" else None
            observed = dual.predict(net, tail, rec, direction, test, path, extra)
            logits = observed.pop("main")
            mains.append(asarray(logits))
            if path == "direct":
                continue
            u, v = net.writes(direction[p], test[o])
            _, delta = dual.response(tail, layer.pick(rec, p), u + v, path)
            actual, norm = baseline.validate(
                tail, lines, p, delta, logits[p, o], path == "external"
            )
            checks.append(asarray(actual))
            norms.append(asarray(norm))
            if path == "external":
                continue
            trace.update({k: asarray(v) for k, v in observed.items()})
            trace["sampleSlots"] = asarray(torch.stack([u, v]))
            trace["general"] = live.general(
                tail, tok, view["general"], device, base, delta
            )
        trace.update(
            logits=np.stack(mains),
            loss=np.stack(curves),
            seconds=np.array(times),
            params=np.array(counts),
            direction=np.stack(directions),
            live=np.stack(checks),
            norm=np.stack(norms),
        )
        result.append(trace)
        print("joint seed", seed, flush=True)
    out.update({"dual_" + k: np.stack([v[k] for v in result]) for k in result[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8534 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8532, "data"), (8533, "extra"))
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
            "sources": [data.PINS[8532], data.PINS[8533]],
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
            "arms": data.ARMS[:3] + data.ARMS[9:13],
            "paths": data.PATHS,
            "layout": "R8520 fields for scalar baseline fitted to role differences. Dual fields store directions, 3 vector readout paths, isolated writes, corrupt and corrected logits, per-row L2 edit changes, native and forced controls. All paths use the same cached marked and contrast states. The two individual scores are summed minus the disabled logits after capture.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
