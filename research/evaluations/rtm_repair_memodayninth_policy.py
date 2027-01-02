"""R9135. Share eight WAL observations, then isolate each optional ninth query."""

import numpy as np
import rtm_repair_memodayninth_data as data
import rtm_repair_memodayreflect_data as source
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodaywal_route import discover, inspect
from rtm_repair_memodaywal_service import Service

SEED = 9135000


def _decide(prob):
    if not np.isfinite(prob).all():
        raise ValueError("Missing posterior for an observed branch")
    return np.round(prob, 12) > 0.5


def simulate(table, plan, fit, previous):
    worlds = [world(SEED + i) for i in range(16)]
    history, change = map(np.stack, zip(*worlds, strict=True))
    order = np.stack([discover(row) for row in history])
    past = (previous["direction"][0, 0, ::2] > 0).astype(int)
    shape = change.shape[:-1]
    log = np.empty((*shape, 8, 3), np.int16)
    code = np.empty(shape, np.int16)
    extra = np.full((*shape, 4, 2), -1, np.int16)
    decision = np.empty((*shape, 5, 32), np.int8)
    calls = np.full((*shape, 5), 8, np.int8)
    weights = 1 << np.arange(7, -1, -1)
    choices = plan["choice"]
    if (
        choices.shape != (256, 4)
        or choices.dtype.kind not in "iu"
        or np.any((choices < -1) | (choices >= 32))
    ):
        raise ValueError("Expected four optional probe ranks per transcript")

    with Service(fit["left"][0, ::2], past) as db:

        def query(sites):
            return np.asarray(db.observe(sites, fresh=True)) ^ past[sites]

        for loc in np.ndindex(shape):
            db.stage(change[loc])
            sites = order[loc[0]]
            _, record = inspect(sites, query, 0)
            log[loc] = record
            key = int(record[:, 1] @ weights)
            code[loc] = key
            out = decision[loc]
            out[0, sites] = _decide(table["posterior"][key])

            # Every choice uses only the common transcript. Even if two arms
            # choose the same rank, each issues its own query on this revision.
            for j, rank in enumerate(choices[key]):
                if rank == -1:
                    out[j + 1] = out[0]
                    continue
                site = int(sites[rank])
                if site in record[:, 0]:
                    raise ValueError("Ninth site was already observed")
                bit = int(query([site])[0])
                extra[loc + (j,)] = site, bit
                calls[loc + (j + 1,)] = 9
                out[j + 1, sites] = _decide(plan["after"][key, rank, bit])
    return {
        "history": history,
        "change": change,
        "order": order,
        "past": past,
        "log": log,
        "code": code,
        "extra": extra,
        "decision": decision,
        "calls": calls,
    }


def report():
    return {
        "run": 9135,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9128, 9134)],
        "seed": SEED,
        "regimes": data.table.REGIMES,
        "layout": (
            "Sixteen new layouts, four regimes and 64 maps. Log rows give site, "
            "change bit and stage. Code packs the first eight replies, earliest "
            "first. Extra gives a site and change bit per plan column, or "
            "(-1,-1) when skipped. Decisions in site order and observation counts "
            "start with the eight-query baseline, followed by the four plans."
        ),
    }, simulate(
        data.table.read(9128), data.read(9134), source.read(9119), source.read(9121)
    )


if __name__ == "__main__":
    data.io.save(data.file(9135, "policy"), *report())
