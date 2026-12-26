"""R7522–23. Read two verified histories without exposing either world bit."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memobranch_layer as layer
import rtm_repair_memofrozen_data as src
import torch
from rtm_repair_memobind_prompt import prompts
from rtm_repair_memobind_run import ordered, probe
from rtm_repair_memobranch_run import answers
from rtm_repair_memolearn_run import collect, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_unique_run import general


def restore(d, name, device):
    split = d["oldPhi"].shape[-1]
    features = d["testPhi"].shape[-1]
    width = d[name + "_internal_direction"].shape[1]
    models = []
    for mode in layer.MODES:
        net = layer.Write(width, features, split)
        weights = {
            k: torch.as_tensor(d[name + "_" + mode + "_" + k.replace(".", "_")])
            for k in net.state_dict()
        }
        net.load_state_dict(weights, strict=True)
        net.eval().requires_grad_(False).to(device)
        if any(
            not torch.equal(v.cpu(), weights[k]) for k, v in net.state_dict().items()
        ):
            raise ValueError("Reader changed on reload")
        models.append(net)
    sizes = np.array([sum(p.numel() for p in m.parameters()) for m in models])
    np.testing.assert_array_equal(sizes, d[name + "_parameters"])
    return models, {"parameters": sizes, "trainError": d[name + "_trainError"]}


def capture(net, tok, name, d, device, ids):
    tail = Tail(net, ids)
    before = general(net, tok, device, d["general"])
    start = perf_counter()
    main, asked, _, _ = prompts(tok, d)
    if not np.array_equal(src.ROWS, d["display"]):
        raise ValueError("Unexpected display")
    models, raw = restore(d, name, device)
    clocks = [perf_counter() - start]
    versions = [p._version for m in models for p in m.parameters()]
    raw["neutral"], raw["tokens"] = pad(main + asked)
    start = perf_counter()
    rec, errors = collect(tail, device, main)
    rec["replayed"] = tail.replay(rec["h"], rec["skip"], rec["aux"])
    raw["h"] = rec["h"].cpu().numpy()
    raw["native"] = rec["logits"].cpu().numpy()
    raw["replayError"] = errors
    clocks.append(perf_counter() - start)
    print("main rows", len(main), flush=True)
    values, channels = [], []
    for world in (0, 1):
        start = perf_counter()
        features = tensors(device, *ordered(d["testPhi"], src.ROWS, world))
        other = tensors(device, d["testPhi"][src.ROWS[:, 0], 1, 1 - world])[0]
        logits, z = answers(tail, rec, models, features, other)
        values.append(logits.cpu().numpy())
        channels.append(z.cpu().numpy())
        clocks.append(perf_counter() - start)
    raw["logits"] = np.stack(values, axis=1)
    raw["channels"] = np.stack(channels)
    start = perf_counter()
    raw["name"] = probe(tail, asked, device).reshape(32, 2, 2, 2, 2)
    clocks.append(perf_counter() - start)
    print("checked", len(asked), flush=True)
    raw["seconds"] = np.array(clocks)
    if versions != [p._version for mod in models for p in mod.parameters()]:
        raise ValueError("Changed trained reader")
    after = general(net, tok, device, d["general"])
    raw.update(
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7522 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7521])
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
    raw = capture(net, tok, name, d, device, ids)

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7521, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": len(raw["tokens"]),
            "forwardTokens": int(raw["tokens"].sum()),
            "layout": "No training. Historical trainError. Main 1024, name 256. Logits off, internal, single, external, direct, bad past, omit, restored, bad probe, both bad, past only, individual only, shared only. Last two are channel ablations. Ordinary controls outside this token count.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
