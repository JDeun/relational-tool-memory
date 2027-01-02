"""R9026-27. Isolated SQL-to-decision and setup measurements at matched exits."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodayrate_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaypacked_run import prepare
from rtm_repair_memodaypriority_sql import Service
from rtm_repair_memodayrate_layer import infer
from rtm_repair_memodayrate_route import route


def batches(k):
    n = 1 if k == 4 else 8
    return [[divmod(t, 4) for t in range(i, i + n)] for i in range(0, 256, n)]


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("GB10 required")
    net = tail.net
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
    banks = [None] * 5
    setup = {
        "setupMs": np.zeros(5),
        "setupPeak": np.zeros(5, dtype=np.int64),
        "setupMJ": np.zeros((5, 2), dtype=np.int64),
        "resident": np.zeros(5, dtype=np.int64),
        "shifts": np.zeros((5, 64)),
        "setupTokens": np.zeros(5, dtype=np.int64),
    }

    def make():
        return prepare(net, tok, heads, obs, device, 4)

    with ExitStack() as stack:
        cuda, meter = _gpu(stack)

        def world(k, w, db, warm=False):
            mode = "internal" if k == 4 else data.ARMS[k]
            direct = mode in ("direct", "late")
            blocks = batches(k)
            if warm:
                blocks = blocks[:4]
            rows = []
            actions, errors = obs["actions"][w], obs["errors"][w]
            cuda.synchronize()
            base = cuda.memory_allocated()
            cuda.reset_peak_memory_stats()
            before = _energy(meter)
            tic = now()
            hist, replies = data.query(db, actions, errors)
            read = now()
            p = route(hist, actions, replies, obs["params"], direct)
            routed = now()
            for indices in blocks:
                start = now()
                score, mid, early, tokens = infer(
                    net, tok, heads, banks[k], obs, p, indices, mode, device
                )
                pred = (score > 0).astype(np.int64)
                cuda.synchronize()
                latency = (now() - start) / 1e6
                rows.append(
                    (pred, score, mid, early, tokens, np.full(len(indices), latency))
                )
            ms = (now() - tic) / 1e6
            after = _energy(meter)
            high = cuda.max_memory_allocated() - base + setup["resident"][k]
            if warm:
                return
            result = {}
            for key, col in zip(
                ("pred", "score", "mid", "early", "tokens", "latency"),
                zip(*rows, strict=True),
                strict=True,
            ):
                v = np.concatenate(col)
                result[key] = v if key == "latency" else v.reshape(64, 4)
            return result | {
                "prob": p,
                "observed": replies,
                "history": hist,
                "sqlMs": (read - tic) / 1e6,
                "routeMs": (routed - read) / 1e6,
                "wallMs": ms,
                "mJ": [before, after],
                "peak": high,
            }

        def warmup():
            bank, _, _ = make()
            with Service(obs["seeds"][0], 1) as db:
                for k in range(5):
                    banks[k] = bank if k else None
                    world(k, 0, db, True)
                    banks[k] = None

        warmup()
        for k in ep["setupOrder"].tolist():
            cuda.synchronize()
            base = cuda.memory_allocated()
            cuda.reset_peak_memory_stats()
            before = _energy(meter)
            tic = now()
            bank, scores, tokens = make()
            cuda.synchronize()
            ms = (now() - tic) / 1e6
            after = _energy(meter)
            setup["setupPeak"][k] = cuda.max_memory_allocated() - base
            del scores
            banks[k] = bank
            setup["resident"][k] = cuda.memory_allocated() - base
            setup["setupMJ"][k] = [before, after]
            setup["setupMs"][k] = ms
            setup["shifts"][k] = bank.shift.cpu().numpy()
            setup["setupTokens"][k] = tokens
            print("prepared", name, k, flush=True)
        records = [[None] * 4 for _ in range(5)]
        for w, order in enumerate(ep["order"].tolist()):
            for k in order:
                with Service(obs["seeds"][w], 1) as db:
                    records[k][w] = world(k, w, db)
                print("served", name, w, k, flush=True)
        return (
            setup
            | ep
            | {
                key: np.asarray([[item[key] for item in row] for row in records])
                for key in records[0][0]
            }
        )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=9024,
        capture=collect,
        block=lambda net: layer.depth(net)[2] - 1,
        layout="Per arm setup of 128 rows in groups of eight and four worlds with real SQL, source inference, tokenization and response. Milliseconds, peak extra bytes and cumulative GPU mJ pairs. Unpadded token counts. Per-request latency repeats each microbatch duration. Direct and late use an exact local lookup. Single executes internal rows one at a time.",
    )
