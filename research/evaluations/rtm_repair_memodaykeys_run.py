"""R8541/42. Compare scalar and native KV writes using one shared frozen capture."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaycontext_layer as layer
import rtm_repair_memodaycontext_run as baseline
import rtm_repair_memodaykeys_data as data
import rtm_repair_memodaykeys_layer as kv
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, make_tail
from rtm_repair_memodaykeys_attention import KeyTail, general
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
    out["query"] = asarray(rec["query"].reshape(256, tail.heads, tail.dim))
    out["scale"] = np.array(tail.scale)
    result = []
    for j, seed in enumerate(data.SEEDS):
        trace = {}
        curves, times, counts, masses, checks, mains = [], [], [], [], [], []
        for path in data.PATHS:
            start = clock(device)
            net, loss = kv.fit(seed, path, tail, a, x, train, y)
            times.append(clock(device) - start)
            counts.append(sum(t.numel() for t in net.parameters()))
            curves.append(asarray(loss))
            for key, t in net.state_dict().items():
                out[f"k{j}_{path}_" + key.replace(".", "_")] = asarray(t)
            keys = net.keys(xt)
            result_path = kv.predict(
                net,
                tail,
                rec,
                keys,
                test,
                path,
                (wrong, restored) if path == "internal" else None,
            )
            logits = result_path.pop("main")
            mass = result_path.pop("mass")
            mains.append(asarray(logits))
            masses.append(asarray(mass))
            if path == "direct":
                continue
            value = net.values(test[o])
            if path == "internal":
                actual, shares = tail.actual(lines, p, keys[p], value)
                live._check_logits(actual, logits[p, o])
                live._check_logits(shares, mass[p, :, 1:])
                trace["liveMass"] = asarray(shares)
                trace["sampleKV"] = asarray(torch.stack([keys[p], value]))
                trace.update({"attn_" + k: asarray(v) for k, v in result_path.items()})
                _, _, forced = kv.response(tail, base, keys[p], value, "internal")
                trace["attn_general"] = general(
                    tail, tok, view["general"], device, base, forced
                )
            else:
                _, _, edit = kv.response(tail, layer.pick(rec, p), keys[p], value, path)
                actual, norm = baseline.validate(
                    tail, lines, p, edit, logits[p, o], True
                )
                trace["externalNorm"] = asarray(norm)
            checks.append(actual)
        trace.update(
            attn_logits=np.stack(mains),
            attn_loss=np.stack(curves),
            attn_seconds=np.array(times),
            attn_params=np.array(counts),
            mass=np.stack(masses),
            attn_live=asarray(torch.stack(checks)),
        )
        result.append(trace)
        print("attention seed", seed, flush=True)
    out.update({k: np.stack([row[k] for row in result]) for k in result[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8541 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8539, "data"), (8540, "extra"))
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
            "sources": [data.PINS[8539], data.PINS[8540]],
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
            "layout": "Shared marked prompts and role contrasts. Scalar fields as in R8520. attn fields use fitted internal, external, direct axes. Mass dimensions are seed, path, prompt, head, and text, episode, relation. Last-query KV and full-pass checks use 120 rows. Single-source removals mask their key completely.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
