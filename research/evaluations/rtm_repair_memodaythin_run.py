"""R8915–16. Seven ordered paths and in-place corrections on the same bindings."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaythin_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybulletin_run import arithmetic_index
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaynotice_run import read
from rtm_repair_memodaynotice_text import direct, general


def response(
    tail, tok, head, obs, i, j, k, device, *, memory=None, external=None, threshold=None
):
    q = obs["questions"][i]
    reports = obs["reports"][i, j]
    if k in (3, 4, 5):
        if memory is None or external is not None:
            raise ValueError("Internal path may only read its own memory")
    elif k not in (0, 1, 2, 6) or external is None or memory is not None:
        raise ValueError("External path expects its own source evidence")
    if k == 0:
        lines = direct(tok, i, q, reports[int(external)])
        logits, n = read(tail, lines, device)
        a, b, c, d = logits.astype(np.float64).ravel()
        return float((a - b) - (c - d) - threshold), external, n, None
    fields = [reports[int(external)]] if k == 1 else reports
    lines = [layer.prompt(tok, i, q, r) for r in fields]
    args = {}
    if memory is not None:
        args = {"binding": memory, "task": i // 32}
    elif k == 6:
        args = {"probability": external}
    h, route, n = layer.early(tail.net, lines, device, **args)
    scores = head(h, i % 2)
    if k == 2:
        score = (1 - external) * scores[0] + external * scores[1]
    else:
        score = scores.mean()
    if route is None:
        return float(score), external, n, h
    result, p = torch.stack((score, route)).cpu().tolist()
    return result, p, n, h


def serve(tail, tok, head, obs, ep, threshold, i, k, device):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    memory = None
    results = []
    for policy in (i, i + 32):
        for j in range(4):
            torch.cuda.reset_peak_memory_stats()
            start = now()
            if k in (3, 4, 5):
                if memory is None:
                    memory = layer.remember(tail, tok, obs, ep, i, k)
                external = None
            else:
                external = layer.experience(ep, policy, k)
            result, p, n, h = response(
                tail,
                tok,
                head,
                obs,
                policy,
                j,
                k,
                device,
                memory=memory,
                external=external,
                threshold=threshold[policy // 32, policy % 2],
            )
            answer = int(result > 0)
            del h
            torch.cuda.synchronize()
            ms = (now() - start) / 1e6
            results.append(
                {
                    "timedPred": answer,
                    "timedScore": result,
                    "timedP": p,
                    "tokens": n,
                    "wallMs": ms,
                    "peakExtra": torch.cuda.max_memory_allocated() - base,
                    "stateBytes": 0
                    if memory is None
                    else memory.state.untyped_storage().nbytes(),
                }
            )
    return {k: np.array([x[k] for x in results]).reshape(2, 4) for k in results[0]}


def diagnostics(tail, tok, head, obs, ep, i, device):
    memory = layer.remember(tail, tok, obs, ep, i, 3)
    binding = memory.state.cpu().numpy().copy()
    result = np.empty((4, 2, 4))
    probability = np.empty_like(result)
    hidden = []
    # Both directions are exercised on each policy, with a shared in-place store.
    for step, flip in enumerate((None, i, i + 32, None)):
        if step:
            for task, policy in enumerate((i, i + 32)):
                value = layer.experience(ep, policy, 3, flip)
                memory.write(task, value)
        for task, policy in enumerate((i, i + 32)):
            arm = (0, 1 + task, 2 - task, 3)[step]
            for j in range(4):
                y, p, _, h = response(
                    tail, tok, head, obs, policy, j, 3, device, memory=memory
                )
                result[arm, task, j] = y
                probability[arm, task, j] = p
                if step == 0:
                    hidden.append(h.cpu().numpy())
    if not np.array_equal(memory.state.cpu().numpy(), binding):
        raise ValueError("Restoration changed binding bytes")
    return {
        "binding": binding,
        "interventionScore": result,
        "interventionP": probability,
        "diagnosticHidden": np.stack(hidden).reshape(2, 4, 2, -1),
    }


def math_panel(tail, tok, device):
    scores, labels = [], []
    for i in range(64):
        ids, answer = general(tok, arithmetic_index(i))
        scores.append(read(tail, [ids], device, digits=8)[0][0, 0])
        labels.append(answer)
    return np.stack(scores), np.array(labels)


@torch.no_grad()
def collect(
    name,
    tail,
    tok,
    obs,
    ep,
    device,
    *,
    trainer=None,
    timer=serve,
    intervene=diagnostics,
):
    if device != "cuda":
        raise ValueError("CUDA required")
    threshold = ep["threshold"][data.MODELS.index(name)] if "threshold" in ep else None
    math0, labels = math_panel(tail, tok, device)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        base = cuda.memory_allocated()
        before = _energy(meter)
        start = now()
        if trainer is None:
            train = layer.calibrate(tail, tok, obs, device)
            head = layer.Reader(train, device)
        else:
            train, head = trainer(tail, tok, obs, device)
        cuda.synchronize()
        trainingMs = (now() - start) / 1e6
        trainingMJ = np.array([before, _energy(meter)])
        trainingPeak = cuda.max_memory_allocated() - base
    print("calibrated", name, trainingMs, flush=True)

    def series(i, k):
        return timer(tail, tok, head, obs, ep, threshold, i, k, device)

    for k in range(7):
        series(0, k)
    raw = [[None] * 32 for _ in range(7)]
    mj = np.full((7, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for block, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                mj[k, block, 0] = _energy(meter)
                for i in range(4 * block, 4 * block + 4):
                    raw[k][i] = series(i, k)
                cuda.synchronize()
                mj[k, block, 1] = _energy(meter)
            print("served", name, block, flush=True)
    costs = {
        k: np.asarray([[row[k] for row in path] for path in raw])
        .swapaxes(1, 2)
        .reshape(7, 64, 4)
        for k in raw[0][0]
    }
    rows = []
    for i in range(32):
        rows.append(intervene(tail, tok, head, obs, ep, i, device))
        if i % 8 == 7:
            print("intervention", name, i + 1, flush=True)
    checks = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for key in (k for k in checks if k.startswith("intervention")):
        checks[key] = checks[key].transpose(1, 2, 0, 3).reshape(4, 64, 4)
    checks["diagnosticHidden"] = (
        checks["diagnosticHidden"].swapaxes(0, 1).reshape(64, 4, 2, -1)
    )
    math1, after = math_panel(tail, tok, device)
    np.testing.assert_array_equal(labels, after)
    return {
        **costs,
        **checks,
        **train,
        "trainingMs": np.array(trainingMs),
        "trainingMJ": trainingMJ,
        "trainingPeak": np.array(trainingPeak),
        "mJ": mj,
        "order": ep["order"],
        "depth": np.array(layer.depth(tail.net)),
        "arithmetic": labels,
        "mathScores": np.stack((math0, math1), axis=1),
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8913,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="Ordered seven paths by policy, four report pairs. Time ms, extra GPU allocation and live binding in bytes. Energy mJ per four task pairs. Training uses old reports only. Binding A,B,task0,task1. Interventions observed, own flip, other flip, restored. Math before and after unhooked. Depth gives total, fusion and stop.",
    )
