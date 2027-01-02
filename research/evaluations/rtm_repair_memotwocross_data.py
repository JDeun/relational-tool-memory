"""R8428. Open a selected SQL account only after receiving a sealed route."""

from hashlib import sha256

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "58d40d7e952ae301ccf9cfa4119ecd3d9cf4b952"
MODELS = ("qwen", "gemma")
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8428, 8434) or label != NAMES[n - 8428]:
        raise ValueError("Invalid run or label")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwocross-{label}.json"


def read(n):
    if n not in range(8428, 8434):
        raise ValueError("Invalid run")
    return io.load(file(n, NAMES[n - 8428]), PINS[n])


ROUTE_DIGEST = "0c88df4276c1b5e3e9855832cabb69963ccf80a8a0fbed5713a54c37ca717d3d"


def routing():
    from rtm_repair_memotwoacct_data import read as load_previous
    from rtm_repair_memotwocross_route import routes

    choice = routes(load_previous(8398), load_previous(8401))
    if (
        choice.shape != (2, 888, 3)
        or choice.dtype != np.int8
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid account decision")
    if (choice[:, 768:] != -1).any() or np.any(
        (choice >= 0) != (choice >= 0)[:, :, :1]
    ):
        raise ValueError("Inconsistent permission")
    return choice


def fetch(store, context, route):
    shape = route.shape
    out = {
        key: np.full(
            (*shape, *tail),
            -1,
            dtype=(np.int64 if key in ("logs", "access") else np.int8),
        )
        for key, tail in (
            ("access", ()),
            ("logs", (2, 3)),
            ("a", (4, 8)),
            ("h", (8,)),
            ("probes", (2,)),
            ("receipts", (2,)),
            ("best", (4,)),
        )
    }
    for m, row, arm in np.argwhere(route >= 0):
        account = 2 * int(context[row]) + int(route[m, row, arm])
        record = store.fetch(account)
        if store.reads[-1] != account or len(store.queries) != 2 * len(store.reads):
            raise AssertionError("Missing SQL intervention")
        ix = (m, row, arm)
        out["access"][ix] = account
        out["logs"][ix] = store.queries[-2:]
        for k in ("a", "h"):
            out[k][ix] = record[k]
        out["probes"][ix] = [record["first"], record["second"]]
        out["receipts"][ix] = [record["r"], record["s"]]
        out["best"][ix] = record["oracle"].argmax(-1)
    if len(store.reads) != np.count_nonzero(route >= 0):
        raise ValueError("Unexpected extra reads")
    return out


def compress(access):
    """Index equivalent forward passes. Never combine requests, worlds or models."""
    if access.shape != (4, 888, 3):
        raise ValueError("Invalid cube")
    opened = access >= 0
    if (opened != opened[0, :, 0][None, :, None]).any() or opened[:, 768:].any():
        raise ValueError("Inconsistent permission")
    world, row, col = np.where(opened)
    triples = np.column_stack((world, row, access[world, row, col]))
    keys, first, inverse = np.unique(
        triples, axis=0, return_index=True, return_inverse=True
    )
    index = np.full(access.shape, -1, dtype=np.int64)
    index[world, row, col] = inverse.ravel()
    return keys, index, (world[first], row[first], col[first])


def report():
    import rtm_repair_memotwoacct_data as old
    from rtm_repair_memotwofetch_data import schedule
    from rtm_repair_memotwofetch_store import Store

    routes = routing()
    if sha256(routes.tobytes()).hexdigest() != ROUTE_DIGEST:
        raise ValueError("Routes changed before SQL")
    context, item, korean = schedule(old.read(8398))
    observations = []
    for w in range(4):
        with Store(seed=842801 + w, n=192, choice=842811 + w) as store:
            observations.append(fetch(store, context, routes))
    output = {
        k: np.stack([x[k] for x in observations], axis=1) for k in observations[0]
    }
    output.update(item=item, korean=korean, context=context, route=routes)
    for n, name in enumerate(MODELS, 8399):
        raw = old.read(n)
        output[name + "Tokens"] = raw["tokens"][768:]
        output[name + "Top"] = raw["top"][768:]
    return {
        "run": 8428,
        "registration": REG,
        "sources": [PINS[n] for n in (8398, 8399, 8400, 8401)],
        "routeDigest": ROUTE_DIGEST,
        "seeds": [842801, 842802, 842803, 842804, 842811, 842812, 842813, 842814],
        "layout": "Model, independent history, request, route. The routes are isolated input, contextual and mirrored contextual. Each open decision made two diagnostic SQL calls. Inactive fields -1. No target days.",
    }, output


if __name__ == "__main__":
    io.save(file(8428, "data"), *report())
