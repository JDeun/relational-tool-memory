"""R7901/02. Load the frozen eight readers and mask the same columns at inference."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memomasknum_data as src
import rtm_repair_memoprecise_data as prev
import rtm_repair_memoprecise_layer as layer
import torch
from rtm_repair_memolearn_run import collect, pad
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memoprecise_run import clock, general, to_key, tokenize
from rtm_repair_tagbank_run import batches

PATHS = layer.PATHS
READERS = (
    "internal",
    "internal",
    "transform",
    "previous",
    "external",
    "constant",
    "direct",
    "wide",
    "external",
    "constant",
    "direct",
    "wide",
    "disabled",
    "position",
)
HIDDEN = (0, 4, 5, 6, 7)


def load_readers(width, stored, device):
    models = {}
    sizes = []
    for path in PATHS:
        net = layer.Reader(width, path)
        state = {}
        for name, ref in net.state_dict().items():
            key = path + "_" + name.replace(".", "_")
            value = torch.from_numpy(stored[key])
            if (
                value.shape != ref.shape
                or value.dtype != ref.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError("Invalid frozen parameters: " + key)
            state[name] = value
        net.load_state_dict(state, strict=True)
        models[path] = net.to(device).eval().requires_grad_(False)
        sizes.append(sum(t.numel() for t in net.parameters()))
    np.testing.assert_array_equal(sizes, stored["params"])
    return models


def mask(key):
    if key.shape[1:] != (3, 57):
        raise ValueError("Expected three full streams")
    out = key.clone()
    out[..., 19:33] = 0
    return out


def measure(tail, rec, models, key, device):
    hidden = mask(key)
    scores, times = [], []
    for i, path in enumerate(READERS):
        if path == "disabled":
            scores.append(rec["logits"])
            times.append(0.0)
            continue
        start = clock(device)
        y, step, gate = models[path](tail, rec, hidden if i in HIDDEN else key)
        times.append(clock(device) - start)
        scores.append(y)
        if i == 0:
            delta, weights = step, gate
    # R7886 path 10 masked the vector after the gate. Check equality to
    # giving all matched readers the same incomplete input matrix.
    prior = models["internal"](tail, rec, key, 1)
    for actual, expected in zip((scores[0], delta, weights), prior, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    relative = (delta.abs() / layer.legacy.rms(rec["h"])).amax(1)
    if relative.max() > layer.LIMIT + 1e-6:
        raise ValueError("Exceeded write bound")
    return torch.stack(scores, 1), delta, np.array(times), weights, relative


def sample():
    # Use the same 120 memory records for both displays. The odd stride
    # traverses different tools, orders and source versions without repeats.
    return 2 * ((np.arange(120) * 37) % 512)


@torch.no_grad()
def capture(tail, tok, d, device, stored):
    general_lines = tokenize(tok, d["general"])
    base, base_err = collect(tail, device, general_lines)
    models = load_readers(tail.width, stored, device)
    raw = {"params": stored["params"]}
    print("loaded frozen weights", len(models), flush=True)
    lines = tokenize(tok, d["testText"].ravel())
    keys = to_key(d["testKey"], device)
    if len(lines) != 1024 or len(keys) != 1024:
        raise ValueError("Changed evaluation layout")
    start = clock(device)
    rec, err = collect(tail, device, lines)
    elapsed = clock(device) - start
    print("test records", len(lines), flush=True)
    scores, delta, times, gates, bound = measure(tail, rec, models, keys, device)
    # Apply each edit during an actual forward pass; keep the replay for controls.
    live = torch.empty_like(scores[:, 0])
    norms = delta.new_empty(len(lines))
    start = clock(device)
    for j, (rows, tokens) in enumerate(batches(lines)):
        y, norm = tail.live(tokens.to(device), delta[rows])
        live[rows] = y
        norms[rows] = norm
        if j % 50 == 0:
            print("live", j, flush=True)
    full = clock(device) - start
    live_error = (live - scores[:, 0]).abs().amax(-1)
    if live_error.max() > 0.003:
        raise ValueError("Live pass did not match")
    # Fresh reconstruction of the prompt and numeric representation from
    # the corrected ledger. Compare with consistent evidence for both versions and orders.
    repaired = tokenize(tok, d["repairedText"])
    new, repair_err = collect(tail, device, repaired)
    restored, _, _ = models["internal"](
        tail, new, mask(to_key(d["repairedKey"], device))
    )
    expected = scores[:, 0].reshape(64, 2, 4, 2, 2)[:, :, [0, 3]].reshape(-1, 2)
    restore = (expected - restored).abs().amax(-1)
    if restore.max() > 0.003:
        raise ValueError("Failed evidence rebuild")
    late = tokenize(tok, d["repairedCheckText"])
    again, check_err = collect(tail, device, late)
    restored_check, _, _ = models["internal"](
        tail, again, mask(to_key(d["repairedCheckKey"], device))
    )
    restore_check = (expected - restored_check).abs().amax(-1)
    if restore_check.max() > 0.003:
        raise ValueError("Failed check rebuild")
    ix = sample()
    if len(general_lines) != len(ix):
        raise ValueError("Expected 120 general lines")
    idx = torch.as_tensor(ix, device=device)
    controls = []
    errors = []
    for order in (0, 1):
        control, last_err = general(
            tail,
            tok,
            device,
            models["internal"],
            mask(keys[idx + order]),
            general_lines,
            base,
        )
        controls.append(control)
        errors.append(last_err)
    raw["controlRows"] = ix
    tokens, lengths = pad(lines)
    raw.update(
        gate=gates.cpu().numpy().reshape(64, 2, 2, 2, 2, 3),
        restoredCheck=restored_check.cpu().numpy(),
        restoreCheckError=restore_check.cpu().numpy(),
        relative=bound.cpu().numpy(),
        testTokens=tokens,
        testLength=lengths,
        logits=scores.cpu().numpy().reshape(64, 2, 2, 2, 2, 14, 2),
        live=live.cpu().numpy().reshape(64, 2, 2, 2, 2, 2),
        liveError=live_error.cpu().numpy(),
        writeNorm=norms.cpu().numpy(),
        restored=restored.cpu().numpy(),
        restoreError=restore.cpu().numpy(),
        control=np.stack(controls),
        testTime=times,
        baseTime=np.array(elapsed),
        liveTime=np.array(full),
        replayError=np.concatenate([err, base_err, *errors, repair_err, check_err]),
    )
    print(
        "verified",
        live_error.max().item(),
        restore.max().item(),
        restore_check.max().item(),
        flush=True,
    )
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7901 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7900])
    frozen = root / prev.file(7883 + j, name).name
    stored = src.io.load(frozen, src.PINS[7883 + j])
    pre = json.loads(frozen.read_text())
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
    if (
        pre["name"] != name
        or pre["revision"] != rev
        or pre["ids"] != ids
        or pre["run"] != 7883 + j
    ):
        raise ValueError("Frozen model mismatch")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(Tail(net, ids), tok, d, device, stored)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7900, 7883 + j, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "readers": READERS,
            "masked": HIDDEN,
            "layout": "Test logits by tool, time order, versions, display, path, answer. General by display, prompt, then disabled delta, KL, baseline and forced top. No training. Shared forward and readout in seconds, cached baseline with zero additional cost.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
