"""R6920/21. Apply the three archived single-display heads without fitting."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_slotread_data as archive
import rtm_repair_slotread_run as before
import rtm_repair_slotrepeat_data as src
import torch

io, PINS = src.io, src.PINS


def run(name, path, root, out, device="cuda"):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6920 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / src.DEST.name, PINS[6919])
    old = io.load(root / src.old.file(6899 + j, name).name, PINS[6899 + j])
    prior = root / archive.file(6911 + j, name).name
    fitted = io.load(prior, PINS[6911 + j])
    meta = json.loads(prior.read_text())
    net, tok, rev, mapped = before.checkpoint.reader(name, path, out)
    ids, prefix = before.checkpoint.alternatives(tok)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or ids != meta["ids"]
        or before.prev.base.block(net) != meta["block"]
        or data["prompt"].shape != (64, 2)
    ):
        raise ValueError("Changed backbone or tasks")
    net.to(device)
    adapter = before.StatusAdapter(old["coef"], src.old.SCALE[j]).to(device)
    np.testing.assert_array_equal(adapter.unit.cpu().numpy(), old["unit"])
    versions = [p._version for p in net.parameters()]
    original = before.ordinary(net, tok, device)
    text = data["prompt"].ravel()
    signs = np.tile(src.SIGNS[1:3], (len(text), 1))
    result = {}
    for k in ("inside", "direct", "literal"):
        head = before.Readout(
            *(fitted[k + v] for v in ("Center", "Scale", "Weight"))
        ).to(device)
        if k == "direct":
            h = before.collect(net, tok, ids, text, device)["hidden"]
            value = (
                head(
                    torch.from_numpy(np.repeat(h, 2, axis=0)).to(device),
                    torch.from_numpy(signs).to(device),
                )
                .cpu()
                .numpy()
            )
            result[k] = h.reshape(64, 2, -1)
        else:
            p = np.repeat(text, 2)
            if k == "literal":
                p = np.array(
                    [src.old.literal(t, s) for t, s in zip(p, signs, strict=True)]
                )
            captured = before.collect(
                net,
                tok,
                ids,
                p,
                device,
                adapter if k == "inside" else None,
                signs,
                head,
            )
            result[k] = captured["hidden"].reshape(64, 2, 2, -1)
            value = captured["score"]
        result[k + "Score"] = value.reshape(64, 2, 2)
        print(k, round(perf_counter() - tic, 2), flush=True)
    after = before.ordinary(net, tok, device)
    result["routeLogits"] = before.collect(
        net, tok, ids, data["route"].ravel(), device
    )["logits"].reshape(64, 2, 2)
    result.update(
        ordinaryError=(original - after).abs().amax(-1).numpy(),
        ordinaryFirst=original.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Parameter mutation or nonfinite state")
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [PINS[x] for x in (6919, 6899 + j, 6911 + j)],
            "name": name,
            "block": meta["block"],
            "ids": ids,
            "prefix": prefix,
            "revision": rev,
            "device": device,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "seconds": perf_counter() - tic,
            "forwardRows": {
                "inside": 256,
                "direct": 128,
                "literal": 256,
                "route": 128,
                "ordinary": 12,
            },
            "layout": "Frozen R6911/12 readouts for 64 new tickets. Each order is scored on its own. Conflict signs in display order (-,+) then (+,-). No training or fitting.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
