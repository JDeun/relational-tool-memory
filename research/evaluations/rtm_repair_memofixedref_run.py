"""R7778/79. Reuse cached pre-MLP states, replacing only the other tool direction."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memofixedref_data as src
import torch
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memopolar_layer import project, shifts


def paired(tail, rec, left, right):
    return project(tail, rec, "internal", shifts(torch.stack([left, right], 1))[:4])


def capture(tail, d, device, source):
    np.testing.assert_array_equal(d["anchor"], np.full(3, 0.25))
    np.testing.assert_array_equal(d["rows"], src.base.ROWS)
    np.testing.assert_array_equal(d["worlds"], src.base.WORLDS)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    rec = {k: tensor(source[k]) for k in ("h", "skip", "aux", "replayed")}
    off = tail.project(tail.replay(rec["h"], rec["skip"], rec["aux"]))
    raw = {"offError": abs(off.cpu().numpy() - source["off"])}
    if raw["offError"].max() > 0.003:
        raise ValueError("Base mismatch")
    direction = tensor(source["frozen_internal_direction"])[3:]
    anchor = tensor(d["anchor"]) @ direction
    fixed = anchor.expand(len(off), -1)
    zero = torch.zeros_like(fixed)
    orientation = tensor(1 - 2 * d["rows"][:, 4])[:, None]
    rows = []
    neutral = []
    errors = []
    for world in range(4):
        variants = []
        for mode in range(2):
            value = (
                source["signals"][world, ..., 3:]
                if mode == 0
                else source["contextSignal"][world, 0]
            )
            x = 0.5 * torch.tanh(16 * tensor(value)) @ direction
            left, right = x.unbind(1)
            prev = (
                source["logits"][world, :4]
                if mode == 0
                else source["contextLogits"][world, 0]
            )
            check = paired(tail, rec, left, right * orientation)
            errors.append(abs(check.cpu().numpy() - prev))
            a = paired(tail, rec, left, fixed)
            b = paired(tail, rec, fixed, right)
            variants.append(torch.stack([a, b]).cpu().numpy())
            if mode == 0:
                n = torch.stack(
                    [paired(tail, rec, left, zero), paired(tail, rec, zero, right)]
                )
                neutral.append(n.cpu().numpy())
        rows.append(np.stack(variants))
    raw.update(
        anchored=np.stack(rows),
        neutral=np.stack(neutral),
        replayError=np.stack(errors).reshape(4, 2, 4, len(off), 2),
        reference=anchor.cpu().numpy(),
    )
    if raw["replayError"].max() > 0.003:
        raise ValueError("Paired write mismatch")
    for k in (0, 1):
        np.testing.assert_array_equal(
            raw["anchored"][:, :, k], raw["anchored"][np.arange(4) ^ (1 << k), :, k]
        )
        np.testing.assert_array_equal(
            raw["neutral"][:, k], raw["neutral"][np.arange(4) ^ (1 << k), k]
        )
    np.testing.assert_array_equal(
        raw["neutral"][:, 0, [0, 2]], raw["neutral"][:, 0, [1, 3]]
    )
    np.testing.assert_array_equal(
        raw["neutral"][:, 1, [0, 1]], raw["neutral"][:, 1, [2, 3]]
    )
    print("replayed", raw["offError"].max(), raw["replayError"].max(), flush=True)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7778 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7777])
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
    source = src.io.load(root / src.base.file(7772 + j, name).name, src.PINS[7772 + j])
    raw = capture(Tail(net, ids), d, device, source)

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7777, 6899 + j, 7772 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Decoder tail replay only. anchored is world, additive or original, side, four signed writes, display, two token logits. neutral replaces the reference with zero. offError and replayError compare against the original paired hardware capture.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
