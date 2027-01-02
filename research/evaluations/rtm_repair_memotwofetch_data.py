"""R8404. Open a selected SQL account only after receiving a sealed route."""

import re

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "067b1a4040592332d648131f399a414249b82450"
MODELS = ("qwen", "gemma")
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8404, 8410) or label != NAMES[n - 8404]:
        raise ValueError("Invalid run or label")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwofetch-{label}.json"


def read(n):
    if n not in range(8404, 8410):
        raise ValueError("Invalid run")
    return io.load(file(n, NAMES[n - 8404]), PINS[n])


def schedule(panel):
    # Reconstruct only the public SQL namespace and target SKU. No role labels.
    rng = np.random.default_rng(839802)
    sku = 4 + rng.permutation(np.arange(24) % 4)
    ids = rng.permutation(96).reshape(24, 2, 2)
    order = rng.permutation(768)
    shape = (24, 2, 2, 2, 2, 2)
    context = np.broadcast_to(ids[:, None, :, :, None, None], shape).ravel()[order]
    item = np.broadcast_to(sku[:, None, None, None, None, None], shape).ravel()[order]
    korean = np.array([bool(re.search("[가-힣]", t)) for t in panel["test"][:, 0]])
    if not all(
        str(i + 1) in phrase
        for i, phrase in zip(item, panel["test"][:, 3], strict=True)
    ):
        raise ValueError("Missing SKU")
    return context, item, korean


def replay(store, context, route):
    if (
        route.shape != (2, 888, 7)
        or not np.isin(route, [-1, 0, 1]).all()
        or (route[:, 768:] != -1).any()
    ):
        raise ValueError("Invalid route")
    accessed = np.full_like(route, -1, dtype=np.int64)
    logs = np.full((*route.shape, 2, 3), -1, dtype=np.int64)
    best = np.full((*route.shape, 4), -1, dtype=np.int8)
    shape = route.shape[:2]
    private = {
        k: np.full((*shape, *extra), -1, dtype=np.int8)
        for k, extra in (
            ("a", (4, 8)),
            ("h", (8,)),
            ("probes", (2,)),
            ("receipts", (2,)),
        )
    }
    for model, row, arm in np.argwhere(route >= 0):
        account = 2 * context[row] + route[model, row, arm]
        before = len(store.reads)
        rec = store.fetch(account)
        if (
            len(store.reads) != before + 1
            or store.reads[-1] != account
            or len(store.queries) != 2 * len(store.reads)
        ):
            raise ValueError("Unexpected SQL access")
        accessed[model, row, arm] = account
        logs[model, row, arm] = store.queries[-2:]
        best[model, row, arm] = rec["oracle"].argmax(-1)
        if arm == 0:
            for k in ("a", "h"):
                private[k][model, row] = rec[k]
            private["probes"][model, row] = [rec["first"], rec["second"]]
            private["receipts"][model, row] = [rec["r"], rec["s"]]
    if len(store.reads) != (route >= 0).sum():
        raise ValueError("Unrequested read")
    return {**private, "access": accessed, "logs": logs, "best": best}


def report():
    import rtm_repair_memotwoacct_data as old
    from rtm_repair_memotwofetch_store import Store

    panel = old.read(8398)
    sealed = old.read(8401)
    context, item, korean = schedule(panel)
    with Store() as store:
        results = replay(store, context, sealed["route"])
    # The model reader must select only its own primary path from this archive.
    results.update(item=item, korean=korean, context=context)
    for n, name in enumerate(MODELS, 8399):
        raw = old.read(n)
        results[name + "Tokens"] = raw["tokens"][768:]
        results[name + "Top"] = raw["top"][768:]
    return {
        "run": 8404,
        "registration": REG,
        "sources": [PINS[i] for i in (8398, 8399, 8400, 8401)],
        "seeds": [840401, 840402],
        "layout": "Route-specific SQL access log. Per active arm two (account, SKU, receipt) triples. Only main-route account data retained for model use. Inactive slots -1. No predicted-item targets.",
    }, results


if __name__ == "__main__":
    io.save(file(8404, "data"), *report())
