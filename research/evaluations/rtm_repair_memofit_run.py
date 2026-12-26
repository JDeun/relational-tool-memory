"""R7597–98. Five candidate edits and a held-out ordinary interference panel."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memofit_data as src
import rtm_repair_memosigned_layer as layer
import torch
from rtm_repair_memobind_prompt import prompts
from rtm_repair_memobind_run import ordered, probe
from rtm_repair_memofit_ordinary import texts as unrelated
from rtm_repair_memolearn_layer import rms
from rtm_repair_memolearn_run import collect, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memosigned_run import blocks, restore, selectors
from rtm_repair_tagbank_run import batches
from rtm_repair_unique_run import general


def answers(tail, rec, readers, gates, features, other, rows):
    a, b, q, wrong = features
    records = [(a, b), (wrong, b), (b, b), (a, b), (a, other), (wrong, other), (a, a)]
    traces = []
    steps = {}
    for state, (u, v) in enumerate(records):
        result = layer.paths(
            tail,
            rec,
            readers,
            gates,
            layer.prior.triple(u, v, q),
            {2: 2, 6: 1}.get(state),
        )
        step = result.pop("step")
        if state in (0, 2, 6):
            steps[state] = step[:, rows].clone()
        traces.append(result)
    live_step = torch.cat([steps[0], steps[6][:1], steps[2][:1]])
    raw = {k: torch.stack([t[k] for t in traces]) for k in traces[0]}
    same = layer.paths(
        tail, rec, readers, gates, layer.prior.triple(a, b, q[:, :1].expand_as(q))
    )
    base = tail.project(rec["replayed"])
    target = base.expand_as(same["logits"]).clone()
    target[:, 3] = 0
    if (
        not torch.equal(same["logits"], target)
        or same["step"].any()
        or not torch.equal(same["clip"], base.expand_as(same["clip"]))
    ):
        raise ValueError("Nonzero edit on indistinguishable choices")
    return {**raw, "liveStep": live_step, "identical": same["norm"]}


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
    reference = np.stack(
        [
            raw["off"][rows],
            *[raw["logits"][0, s, 0, worlds, rows] for s in range(3)],
            *[raw["logits"][t, 0, 0, worlds, rows] for t in (6, 2)],
        ]
    )
    raw.update(liveLogits=logits, liveNorm=norms, liveError=np.abs(logits - reference))
    if (
        norms[0].any()
        or not norms[1:].any(axis=1).all()
        or raw["liveError"].max() > 0.003
    ):
        raise ValueError("Failed live audit")


def distributions(tail, before, states):
    def project(h):
        z = tail.head(h)
        return (tail.cap * torch.tanh(z / tail.cap) if tail.cap else z).float().cpu()

    base = project(states[0])
    err = (base - before).abs().amax(-1)
    if err.max() > 0.003:
        raise ValueError("Ordinary prompt replay mismatch")
    logp = base.double().log_softmax(-1)
    p = logp.exp()
    rows = []
    for h in states[1:]:
        z = project(h)
        logq = z.double().log_softmax(-1)
        rows.append(
            {
                "alteredIds": z.argmax(-1),
                "maxLogitDiff": (base - z).abs().amax(-1),
                "tvBlocks": blocks(0.5 * (p - logq.exp()).abs()),
                "klBlocks": blocks(p * (logp - logq)),
            }
        )
    return dict(
        baseIds=base.argmax(-1).numpy(),
        stressNativeError=err.numpy(),
        stressFinal=states.cpu().numpy(),
        **{k: torch.stack([v[k] for v in rows]).numpy() for k in rows[0]},
    )


def stress(tail, tok, d, device, reader, gate):
    idx = d["unrelated"]
    a, b, q = tensors(
        device, d["testPhi"][idx, 0, 0], d["testPhi"][idx, 1, 0], d["testPhi"][idx, 2]
    )
    texts = unrelated(tok, d)
    rec, _ = collect(tail, device, texts)
    rec["replayed"] = tail.replay(rec["h"], rec["skip"], rec["aux"])
    _, new = layer.proposals(
        tail, rec, reader, gate, layer.prior.triple(a, b, q), "feedback"
    )
    states = torch.cat([rec["replayed"][None], layer.final_states(tail, rec, new)])
    # Use identical token IDs for native full-vocabulary and tail passes.
    before = torch.stack(
        [
            tail.net(
                input_ids=torch.tensor([line], device=device),
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[0, -1]
            .float()
            .cpu()
            for line in texts
        ]
    )
    ids, length = pad(texts)
    reference = [
        tok(str(s), return_tensors="pt").input_ids[0].tolist() for s in d["general"]
    ]
    ordinary, _ = collect(tail, device, reference)
    return dict(
        **distributions(tail, before, states),
        stressH=rec["h"].cpu().numpy(),
        stressIds=ids,
        stressLength=length,
        referenceH=ordinary["h"].cpu().numpy(),
        stressNorm=layer.magnitude(new).cpu().numpy(),
    )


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
    results = []
    for world in (0, 1):
        start = perf_counter()
        features = tensors(device, *ordered(d["testPhi"], src.ROWS, world))
        other = tensors(device, d["testPhi"][src.ROWS[:, 0], 1, 1 - world])[0]
        results.append(
            answers(tail, rec, readers, gates, features, other, d["liveRows"])
        )
        clocks.append(perf_counter() - start)
    axes = {
        "logits": 3,
        "clip": 2,
        "scale": 1,
        "midError": 2,
        "priorError": 1,
        "postError": 1,
        "norm": 2,
        "identical": 1,
    }
    for k, axis in axes.items():
        raw[k] = np.stack([r[k].cpu().numpy() for r in results], axis=axis)
    raw["liveStep"] = np.where(
        d["liveWorld"][None, :, None],
        results[1]["liveStep"].cpu().numpy(),
        results[0]["liveStep"].cpu().numpy(),
    )
    start = perf_counter()
    raw["name"] = probe(tail, asked, device).reshape(32, 2, 2, 2, 2)
    clocks.append(perf_counter() - start)
    print("checked", len(asked), flush=True)
    start = perf_counter()
    live(tail, rec, main, d, device, raw)
    clocks.append(perf_counter() - start)
    print("live", raw["liveError"].max(), flush=True)
    start = perf_counter()
    raw.update(stress(tail, tok, d, device, readers[0], gates[0]))
    clocks.append(perf_counter() - start)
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
    n = 7597 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7596])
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
            "sources": [src.PINS[k] for k in (7596, 6899 + j)],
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
            "layout": "Main 1024, name 256. Logits by state, sign, reader, world, row, option. States clean, wrong past, omit past, restore, wrong check, both wrong, past alone. Signs unmarked, first, last. Readers signed feedback, vector, external, direct, unmarked feedback, previous feedback, centered logits. Stress arrays by sign, 24 open then 24 matched prompts, TV and KL in 2048-token blocks. Ordinary and 6x64 live passes counted separately.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
