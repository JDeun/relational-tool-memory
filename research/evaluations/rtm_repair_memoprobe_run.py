"""R7612–13. Same-input donor grid and decoder disagreement interventions."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoprobe_data as src
import rtm_repair_memoprobe_layer as layer
import torch
from rtm_repair_memobind_prompt import prompts
from rtm_repair_memobind_run import ordered, probe
from rtm_repair_memolearn_layer import rms
from rtm_repair_memolearn_run import collect, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memosigned_run import restore, selectors
from rtm_repair_tagbank_run import batches
from rtm_repair_unique_run import general


def slots(d):
    return (d["liveRows"] // 32 % 4) * 2 + d["liveWorld"]


def answers(tail, rec, readers, gates, d, device, rows):
    phi = d["testPhi"]
    group = rows[:, 0] // 4 * 4
    q = tensors(device, ordered(phi, rows, 0)[2])[0]
    n = len(group)
    bank = tensors(device, *[phi[group + a // 2, :2, a % 2] for a in range(8)])

    def evaluate(a, b, query):
        dist = layer.prior.triple(bank[a][:, 0], bank[b][:, 1], query)
        return layer.paths(tail, rec, readers, gates, dist)

    logits = np.empty((8, 8, 5, 5, n, 2), np.float32)
    alpha = np.empty((8, 8, 5, n), np.float32)
    picked = slots(d)
    steps = np.full((5, len(picked), rec["h"].shape[-1]), np.nan, np.float32)
    for a in range(8):
        for b in range(8):
            y, w, s = evaluate(a, b, q)
            logits[a, b] = y.cpu().numpy()
            alpha[a, b] = w.cpu().numpy()
            if a == b:
                take = picked == a
                steps[:, take] = s[:, d["liveRows"][take]].cpu().numpy()
        print("first slot", a, flush=True)
    same, _, edits = evaluate(0, 1, q[:, :1].expand_as(q))
    base = tail.project(rec["replayed"])
    target = base.expand_as(same).clone()
    target[4] = 0
    if not torch.equal(same, target) or edits.any():
        raise ValueError("Nonzero edit on indistinguishable choices")
    restore = np.empty((8, 5, 5), np.float32)
    for a in range(8):
        revised, w, _ = evaluate(a, a, q)
        restore[a] = np.abs(logits[a, a] - revised.cpu().numpy()).max(axis=(-1, -2))
        np.testing.assert_array_equal(alpha[a, a], w.cpu().numpy())
    if restore.any() or not np.isfinite(steps).all():
        raise ValueError("Failed recovery or missing step")
    return {
        "logits": logits,
        "alpha": alpha,
        "liveStep": steps,
        "restoreError": restore,
    }


def live(tail, rec, main, d, device, raw):
    rows, worlds = d["liveRows"], d["liveWorld"]
    if rows.shape != (64,) or worlds.shape != rows.shape:
        raise ValueError("Changed live audit")
    logits = np.zeros((6, len(rows), 2), np.float32)
    norms = np.zeros((6, len(rows)), np.float32)
    delta = tensors(device, raw["liveStep"])[0] * rms(rec["h"][rows])[None]
    for ix, x in batches([main[i] for i in rows]):
        for k, v in enumerate((torch.zeros_like(delta[0, ix]), *delta[:, ix])):
            y, norm = tail.live(x.to(device), v)
            logits[k, ix] = y.cpu().numpy()
            norms[k, ix] = norm.cpu().numpy()
    source = slots(d)
    reference = np.stack(
        [
            raw["off"][rows],
            *[raw["logits"][source, source, 0, k, rows] for k in range(5)],
        ]
    )
    raw.update(liveLogits=logits, liveNorm=norms, liveError=np.abs(logits - reference))
    if (
        norms[0].any()
        or not norms[1:].any(axis=1).all()
        or raw["liveError"].max() > 0.003
    ):
        raise ValueError("Failed live audit")


def capture(net, tok, name, d, device, ids):
    tail = Tail(net, ids)
    before = general(net, tok, device, d["general"])
    main, asked, _, _ = prompts(tok, d)
    readers = restore(d, name, device)
    gates = selectors(d, name, device)
    if not np.array_equal(src.ROWS, d["display"]):
        raise ValueError("Unexpected display")
    versions = [p._version for m in gates + readers for p in m.parameters()]
    raw, clocks = {}, []
    raw["neutral"], raw["tokens"] = pad(main + asked)
    start = perf_counter()
    rec, errors = collect(tail, device, main)
    rec["replayed"] = tail.replay(rec["h"], rec["skip"], rec["aux"])
    raw["h"] = rec["h"].cpu().numpy()
    raw["native"] = rec["logits"].cpu().numpy()
    raw["replayError"] = errors
    clocks.append(perf_counter() - start)
    print("main rows", len(main), flush=True)
    raw["off"] = tail.project(rec["replayed"]).cpu().numpy()
    start = perf_counter()
    raw.update(answers(tail, rec, readers, gates, d, device, src.ROWS))
    clocks.append(perf_counter() - start)
    start = perf_counter()
    raw["name"] = probe(tail, asked, device).reshape(32, 2, 2, 2, 2)
    clocks.append(perf_counter() - start)
    print("checked", len(asked), flush=True)
    start = perf_counter()
    live(tail, rec, main, d, device, raw)
    clocks.append(perf_counter() - start)
    print("live", raw["liveError"].max(), flush=True)
    raw["seconds"] = np.array(clocks)
    if versions != [p._version for mod in gates + readers for p in mod.parameters()]:
        raise ValueError("Changed reader or selector")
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
    n = 7612 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7611])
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
            "sources": [src.PINS[k] for k in (7611, 6899 + j)],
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
            "layout": "1024 full prompts and 256 name probes. Logits by first and second donor slot, reader (feedback post-angle, pre-angle, vector, external, direct), action (unmarked, lean first, lean second, first only, second only), display, option. Verify restoration on eight diagonals, 6x64 full passes and ordinary controls separately.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
