"""R922. Compare exhaustive and prefix-only paired reads on a frozen language model."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import rtm_recheck_budget_fit as fit
import torch

train = fit.train
write, cross, BATCH = train.write, train.cross, train.BATCH
DIGEST = "12c2a5558072a1469e23ad58b6cca4d8ddc39b6507c222da107db7cb2dbe6bee"
MARGINS = "3814ee8cd1ba16a4bedc13407dcc34042095fd33fa405844dc0dc628346d118c"
NODES = [
    (i, j) for j in range(8) for i in range(-1, j) if 8 - j > (2 if i == -1 else 1)
]
PAIRS = list(combinations(range(8), 2))


def sequential(margins, query):
    chosen = [[] for _ in margins]
    trace = []
    for j in range(8):
        ids = []
        for i, pair in enumerate(chosen):
            if len(pair) == 2:
                continue
            if 8 - j == 2 - len(pair):
                pair.append(j)
                continue
            prefix = pair[0] if pair else -1
            ids.append(i * len(NODES) + NODES.index((prefix, j)))
        if ids:
            for idx, score in zip(ids, query(ids), strict=True):
                i, node = divmod(idx, len(NODES))
                trace.append([idx, score])
                if margins[i][node] + score >= 0:
                    chosen[i].append(j)
    return [PAIRS.index(tuple(pair)) for pair in chosen], trace


def run(args):
    source = write.fresh.read(args.data)
    assert source["run"] == 922 and not args.output.exists()
    assert set(source["held"]) == {"x"} and write.projection.digest(source) == DIGEST
    margins = write.fresh.read(args.margin)
    assert write.projection.digest(margins) == MARGINS
    assert len(margins) == 384 and all(len(row) == 27 for row in margins)
    frozen = source["bridges"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(
            write.projection.reshape(bridge.projection[:, 16:32])
        )
    public = json.loads(args.public.read_bytes())["public"]
    batch = runtime.batch([cross.tool_prompt(0)] * BATCH)
    held, change = fit.tensors(source["held"]["x"], runtime.device)
    zero = torch.zeros(8, 8, device=runtime.device)

    def odds(mem, delta, w):
        return runtime.odds(batch, bridge, write.write(mem, delta, w, True))

    def objective(mem, delta, w):
        with torch.no_grad():
            ref = odds(mem, delta, zero).sigmoid()
        return odds(mem, delta, w).sigmoid() - ref

    @torch.no_grad()
    def read(w, active=True, repeat=False):
        mem, delta = (held, change) if active else (held, torch.zeros_like(change))
        if repeat:
            mem = held.clone()
            mem[:, 16:24] = mem[:, 24:32]
            delta = mem[:, 24:32] - mem[:, 16:24]
        return torch.cat(
            [
                runtime.odds(batch, bridge, write.write(a, c, w, active))
                for a, c in zip(mem.split(BATCH), delta.split(BATCH), strict=True)
            ]
        )

    with torch.no_grad():
        before = list(
            cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    w, loss = fit.fit(source, objective, runtime.device)
    torch.cuda.synchronize()
    training = perf_counter() - start
    print(args.model, "trained", training, flush=True)
    start = perf_counter()
    ref = read(zero)
    learned = read(w)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    print(args.model, "paired", elapsed, flush=True)
    prior = read(zero, False)
    withdrawn = read(w, False)
    restored = read(w)
    removed = read(zero)
    same_ref = read(zero, repeat=True)
    same = read(w, repeat=True)

    @torch.no_grad()
    def query(ids):
        # Repeat a reached state to fill the last batch, never an unvisited sibling.
        padded = ids + [ids[-1]] * (-len(ids) % BATCH)
        parts = []
        for idx in torch.tensor(padded, device=held.device).split(BATCH):
            parts.append(objective(held[idx], change[idx], w))
        return torch.cat(parts)[: len(ids)].cpu().tolist()

    torch.cuda.synchronize()
    start = perf_counter()
    pairs, trace = sequential(margins, query)
    prefix_seconds = perf_counter() - start
    outputs = {
        "currentOnly": same.sigmoid() - same_ref.sigmoid(),
        "frozen": ref.sigmoid(),
        "learned": learned.sigmoid(),
        "residual": learned.sigmoid() - ref.sigmoid(),
        "removed": removed.sigmoid() - ref.sigmoid(),
        "restored": restored.sigmoid() - ref.sigmoid(),
        "retracted": withdrawn.sigmoid() - prior.sigmoid(),
    }
    with torch.no_grad():
        after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(
        not p.requires_grad and p.grad is None
        for model in (runtime.model, bridge)
        for p in model.parameters()
    )
    proof = {
        "run": 922,
        "pairs": pairs,
        "trace": trace,
        "prefixSeconds": prefix_seconds,
        "margins": MARGINS,
        "report": write.hidden.sha256_file(args.report),
        "model": args.model,
        "inputs": write.projection.digest(source),
        "ordinary": ordinary,
        "predictions": {k: v.cpu().tolist() for k, v in outputs.items()},
        "peakBytes": torch.cuda.max_memory_allocated(),
        "readSeconds": elapsed,
        "trainSeconds": training,
        "matrix": w.cpu().tolist(),
        "trainingLoss": loss,
        "same": float((same - same_ref).abs().max()),
        "withdraw": float((prior - withdrawn).abs().max()),
        "restore": float((learned - restored).abs().max()),
        "remove": float((ref - removed).abs().max()),
    }
    write.fresh.write(args.output, proof)
    print(args.model, proof["withdraw"], proof["restore"], proof["remove"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model", choices=("olmo-1b", "qwen-2b", "gemma-e2b"), required=True
    )
    for k in ("checkpoint", "bridge", "report", "public", "data", "margin", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args())
