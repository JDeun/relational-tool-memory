"""R8975–76. Route all new source worlds and time one fixed mixed world."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodayalignment_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodayalignment_extra import states
from rtm_repair_memodayalignment_layer import Router
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybudgetexit_run import single
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaycohort_fit import restore


@torch.no_grad()
def routes(tail, obs, ep, device):
    def module():
        return Router(restore(ep, "full", device), float(ep["coefficient"])).eval()

    if hasattr(tail.net, "rtm_cohort"):
        raise ValueError("Adapter slot in use")
    tail.net.add_module("rtm_cohort", module())
    try:
        net = tail.net.rtm_cohort
        trace = []
        for t in range(4):
            net.write(states(obs, t))
            trace.append(net())
        x = net.state.clone()
        outside = module()
        outside.write(x)
        logits = torch.stack((net("off"), net("full"), net(), outside()))
        if not torch.equal(logits[2], logits[3]):
            raise ValueError("Outside computation mismatch")
        obs2 = obs | {"observed": obs["observed"].copy()}
        counter = []
        for g in range(8):
            row = obs2["observed"][:, :, g, 0]
            saved = row.copy()
            row[..., 2] = row[..., 0] + row[..., 1] - row[..., 2]
            net.write(states(obs2))
            changed = net()
            other = torch.arange(8, device=device) != g
            if not torch.equal(changed[:, :, other], logits[2][:, :, other]):
                raise ValueError("Changed an unrelated group")
            counter.append(changed[:, :, g])
            row[:] = saved
            net.write(states(obs2))
            if not torch.equal(logits[2], net()):
                raise ValueError("Failed to restore memory")
        return {
            "progress": torch.stack(trace).cpu().numpy(),
            "logits": logits.cpu().numpy(),
            "counter": torch.stack(counter, dim=2).cpu().numpy(),
        }
    finally:
        del tail.net.rtm_cohort


def probabilities(logits, analytical):
    p = 1 / (1 + np.exp(-logits.astype(np.float64)))
    all_p = np.stack([p[0], p[1], p[2], analytical[0], p[3], analytical[1]], axis=2)
    return all_p.reshape(*all_p.shape[:3], 64)


def potential(tail, tok, heads, obs, device):
    """Both potential sources use a single unpadded row; no confidence input."""
    pair = np.empty((64, 4, 2, 2))
    counts = np.empty((64, 4, 2), dtype=np.int64)
    for i, q in enumerate(obs["questions"]):
        for j, b in np.ndindex(4, 2):
            line = layer.prompt(tok, i, q, obs["reports"][i, j, b])
            middle = []
            h, _, n = layer.early(
                tail.net,
                [line],
                device,
                observer=middle.append,
            )
            pair[i, j, b] = (
                torch.stack([heads[0](middle[0], i % 2)[0], heads[1](h, i % 2)[0]])
                .cpu()
                .numpy()
            )
            counts[i, j, b] = n
        if i % 16 == 15:
            print("potential", i + 1, flush=True)
    return {"pair": pair, "lengths": counts}


def series(tail, tok, heads, obs, prob, start, device):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    records = []
    for i in range(start, start + 8):
        for j in range(4):
            torch.cuda.reset_peak_memory_stats()
            tic = now()
            p = float(prob[i])
            # Mathematical ties choose A. The previous reader refuses the neutral
            # sentinel, so pass its predecessor without enabling an early exit.
            if abs(p - 0.5) <= 1e-12:
                p = 0.499999999999
            score, mid, early, n = single(tail, tok, heads, obs, i, j, device, p, True)
            decision = int(score > 0)
            torch.cuda.synchronize()
            elapsed = (now() - tic) / 1e6
            records.append(
                {
                    "pred": decision,
                    "early": early,
                    "score": score,
                    "mid": mid,
                    "tokens": n,
                    "wallMs": elapsed,
                    "peakExtra": torch.cuda.max_memory_allocated() - base,
                }
            )
    return {k: np.asarray([r[k] for r in records]).reshape(8, 4) for k in records[0]}


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("Expected CUDA")
    heads = [
        layer.Reader(
            {
                k: obs[name + "_" + (prefix + k.title() if prefix else k)]
                for k in ("mean", "scale", "coef")
            },
            device,
        )
        for prefix in ("mid", "")
    ]
    torch.cuda.synchronize()
    start = now()
    evidence = routes(tail, obs, ep, device)
    prob = probabilities(evidence["logits"], ep["analytical"])
    torch.cuda.synchronize()
    prep = np.array((now() - start) / 1e6)
    measured = prob[1, 0]
    print("prepared", name, flush=True)
    rows = potential(tail, tok, heads, obs, device)

    def block(k, b):
        return series(tail, tok, heads, obs, measured[k], b * 8, device)

    for k in range(6):
        block(k, 0)
    values = [[None] * 8 for _ in range(6)]
    mj = np.full((6, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for b, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                mj[k, b, 0] = _energy(meter)
                values[k][b] = block(k, b)
                cuda.synchronize()
                mj[k, b, 1] = _energy(meter)
            print("served", name, b + 1, flush=True)
    measured = {
        key: np.asarray([[r[key] for r in path] for path in values]).reshape(6, 64, 4)
        for key in values[0][0]
    }
    return (
        evidence
        | rows
        | measured
        | {
            "mJ": mj,
            "order": ep["order"],
            "routingAuditMs": prep,
            "depth": np.array(layer.depth(tail.net)),
        }
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8973,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="Device routing on all 384 worlds. Routing audit ms includes module preparation, diagnostic runs and restoration. Individual row readings at both depths. Timed mixed world zero uses cached probabilities for every path. Request ms, incremental bytes, GPU mJ per 32 requests.",
    )
