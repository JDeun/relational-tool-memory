"""R7633–34. Replay opposite two-memory edits on the same frozen decoder inputs."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memojoin_layer as layer
import rtm_repair_memoodd_data as src
import torch
from rtm_repair_memojoin_run import inputs, tokens
from rtm_repair_memolearn_layer import rms
from rtm_repair_memolearn_run import pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_tagbank_run import batches


def restore(raw, split, width, features, mode, device):
    model = layer.Join(width, features, split)
    model.load_state_dict(
        {
            k: torch.as_tensor(raw[mode + "_" + k.replace(".", "_")])
            for k in model.state_dict()
        },
        strict=True,
    )
    return model.to(device).eval().requires_grad_(False)


def normalize(x, scale):
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True) / (x.shape[-1] ** 0.5)
    return x * scale / torch.where(norm > 0, norm, 1.0)


def square(tail, rec, mode, pair, sign):
    a, b = pair.unbind(1)
    return torch.stack(
        [layer.render(tail, rec, mode, int(l) * a, int(r) * b) for l, r in sign]
    )


def contrast(x):
    return ((x[0] - x[1]) - (x[2] - x[3])) * 0.25


def replay(tail, rec, nets, d, plan, device):
    h = rec["h"]
    logits = []
    dots = []
    steps = []
    checks = []
    sign = plan["sign"]
    idx = plan["index"]
    for world in src.prior.WORLDS:
        x, orient = tensors(device, *inputs(d["testPhi"], d["rows"], world))
        trace = []
        for net, mode in zip(nets, ("internal", "external"), strict=True):
            one, two, _ = net(h, x, orient)
            pair = one + two
            if mode == "internal":
                v = pair[:, 0]
                w = pair[:, 1]
                dots.append((32 * (v * w).mean(1)).cpu().numpy())
                steps.append(
                    torch.stack([int(l) * v[idx] + int(r) * w[idx] for l, r in sign])
                    .cpu()
                    .numpy()
                )
            ordinary = square(tail, rec, mode, pair, sign)
            normalized = square(
                tail, rec, mode, normalize(pair, float(plan["scale"])), sign
            )
            trace.extend((ordinary, normalized))
            for k in (0, 1):
                single = pair.clone()
                single[:, k] = 0
                checks.append(
                    contrast(square(tail, rec, mode, single, sign)).abs().max().item()
                )
        logits.append(torch.stack([trace[k] for k in (0, 2, 1, 3)]).cpu().numpy())
    if max(checks) > 0:
        raise ValueError("Surviving single-record signal")
    live_step = (
        np.stack(steps)
        .transpose(0, 2, 1, 3)[plan["world"], np.arange(len(idx))]
        .transpose(1, 0, 2)
    )
    return {
        "logits": np.stack(logits),
        "dot": np.stack(dots),
        "liveStep": live_step,
        "zero": np.asarray(checks),
    }


def capture(net, tok, device, ids, d, plan, raw):
    tail = Tail(net, ids)
    rec = {
        k: torch.as_tensor(raw[k], device=device)
        for k in ("h", "skip", "aux", "replayed")
    }
    nets = [
        restore(
            raw, d["oldPhi"].shape[-1], tail.width, d["testPhi"].shape[-1], mode, device
        )
        for mode in ("internal", "external")
    ]
    lines = tokens(tok, d["runs"][:, :, 1], d["rows"])
    for old, new in zip((raw["neutral"], raw["tokens"]), pad(lines), strict=True):
        np.testing.assert_array_equal(old, new)
    final = tail.replay(rec["h"], rec["skip"], rec["aux"])
    saved = abs(tail.project(final).cpu().numpy() - raw["off"]).max()
    out = replay(tail, rec, nets, d, plan, device)
    full = out["logits"][:, :2, 0]
    original = raw["logits"][:, [0, 3]]
    out["replayError"] = np.array([saved, abs(original - full).max()])
    if out["replayError"].max() > 0.003:
        raise ValueError("Changed original intervention")
    idx = plan["index"]
    delta = tensors(device, out["liveStep"])[0] * rms(rec["h"][idx])[None]
    values = np.empty((4, 16, 2), np.float32)
    norms = np.empty((4, 16), np.float32)
    for ix, x in batches([lines[i] for i in idx]):
        for k, v in enumerate(delta[:, ix]):
            y, n = tail.live(x.to(device), v)
            values[k, ix] = y.cpu().numpy()
            norms[k, ix] = n.cpu().numpy()
    reference = np.stack([out["logits"][plan["world"], 0, k, idx] for k in range(4)])
    out.update(
        liveLogits=values,
        liveNorm=norms,
        liveError=abs(values - reference),
        tokens=raw["tokens"][idx],
    )
    if out["liveError"].max() > 0.003 or not norms.any(1).all():
        raise ValueError("Changed live interventions")
    print("full checks", out["liveError"].max(), flush=True)
    return out


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7633 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    plan = src.io.load(root / src.DEST.name, src.PINS[7632])
    d = src.io.load(root / src.prior.DEST.name, src.PINS[7623])
    saved = src.io.load(root / src.prior.file(7624 + j, name).name, src.PINS[7624 + j])
    prior = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(prior, src.PINS[6899 + j])
    info = json.loads(prior.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != info["revision"]
        or ids != info["ids"]
    ):
        raise ValueError("Unexpected model")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(net, tok, device, ids, d, plan, saved)

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7623, 7624 + j, 7632, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": 4 * len(raw["tokens"]),
            "forwardTokens": 4 * int(raw["tokens"].sum()),
            "layout": "Logits by four worlds, internal/external/raw then two normalized modes, signs ++,+-,-+,--, display, option. Original and zero controls. Live full passes by sign on 16 tasks.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
