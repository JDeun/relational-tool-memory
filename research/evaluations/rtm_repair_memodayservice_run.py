"""R8982–83. Warm service trial from real SQL reads to 32 report decisions."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns

import numpy as np
import rtm_repair_memodayservice_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodayalignment_layer import Router
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybudgetexit_run import single
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaycohort_fit import restore
from rtm_repair_memodaymigration_sql import Service
from rtm_repair_memodayservice_route import observe, predict


def trial(tail, tok, heads, obs, db, g, b, mode, router, resident, cuda, meter, device):
    if router is not None:
        router.state = None
    internal = mode in ("off", "aligned")
    if internal:
        tail.net.add_module("rtm_cohort", router)
    try:
        chosen = tail.net.rtm_cohort if internal else router
        cuda.synchronize()
        base = cuda.memory_allocated()
        cuda.reset_peak_memory_stats()
        answers = []
        start_mj = _energy(meter)
        cpu = process_time_ns()
        tic = now()
        observed = observe(db, g, obs["corrupt"][b])
        read = now()
        prob = predict(observed, mode, chosen)
        selected = now()
        for i in range(8):
            p = float(prob[i])
            if abs(p - 0.5) <= 1e-12:
                p = 0.499999999999
            for j in range(4):
                score, _, early, n = single(
                    tail, tok, heads, obs, 8 * g + i, j, device, p, True
                )
                answers.append((int(score > 0), early, n))
                if len(answers) == 1:
                    cuda.synchronize()
                    first = now()
        cuda.synchronize()
        stop = now()
        elapsed = process_time_ns() - cpu
        end_mj = _energy(meter)
        peak = cuda.max_memory_allocated() - base
        history, changed, _, actions, replies = observed
        pred, early, tokens = np.asarray(answers, dtype=np.int64).T
        return {
            "history": history,
            "changed": changed,
            "actions": actions,
            "replies": replies,
            "prob": prob,
            "pred": pred,
            "early": early,
            "tokens": tokens,
            "observeMs": (read - tic) / 1e6,
            "routeMs": (selected - read) / 1e6,
            "firstMs": (first - tic) / 1e6,
            "wallMs": (stop - tic) / 1e6,
            "cpuMs": elapsed / 1e6,
            "mJ": np.array([start_mj, end_mj], dtype=np.int64),
            "peakExtra": peak + resident,
            "resident": resident,
        }
    finally:
        if internal:
            del tail.net.rtm_cohort
        if router is not None:
            router.state = None


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda" or hasattr(tail.net, "rtm_cohort"):
        raise ValueError("Expected CUDA and a vacant adapter slot")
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
    cuda = torch.cuda
    cuda.synchronize()
    before = cuda.memory_allocated()
    router = Router(restore(ep, "full", device), float(ep["coefficient"])).eval()
    cuda.synchronize()
    params = cuda.memory_allocated() - before
    if params <= 0:
        raise ValueError("Missing resident module")
    rows = [[None] * 16 for _ in data.ARMS]
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        dbs = [stack.enter_context(Service(seed, 1)) for seed in obs["seeds"]]

        def serve(k, b):
            analytic = data.ARMS[k] == "analytic"
            return trial(
                tail,
                tok,
                heads,
                obs,
                dbs[b // 8],
                b % 8,
                b,
                data.ARMS[k],
                None if analytic else router,
                0 if analytic else params,
                cuda,
                meter,
                device,
            )

        for k in range(4):
            serve(k, 0)
        for b, order in enumerate(obs["order"].tolist()):
            for k in order:
                rows[k][b] = serve(k, b)
            print("served", name, b + 1, flush=True)
    return {
        key: np.asarray([[item[key] for item in path] for path in rows])
        for key in rows[0][0]
    } | {"order": obs["order"]}


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8980,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="Path by group. Wall ms from history through 32 single decisions. First ms includes full planning and source choice. CPU process ms, interval GPU counters mJ, peak extra allocated CUDA bytes over warm common model, including separate resident module charge on applicable arms. One module attached internally or held externally; state cleared between blocks. In-memory DB creation and model initialization excluded.",
    )
