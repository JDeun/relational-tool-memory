"""R8634. Reuse frozen rank and direct readers, with fresh two-query orders."""

import sqlite3

import rtm_repair_memodaymirror_data as data
from rtm_repair_memodaycontext_sql import candidates, generate


def report():
    old = data.prior.read(8624)
    out = {
        name + "_" + key: old[name + "_" + key]
        for name in data.MODELS
        for key in ("learned", "internal_v", "linearF_v", "finalMean")
    }
    if any(out[name + "_finalMean"].any() for name in data.MODELS):
        raise ValueError("Direct margin must have zero center for antisymmetry")
    ledger = generate(863302, 32)
    out.update({"test_" + k: v for k, v in ledger.items()})
    for key, obs in (
        ("test", "observed"),
        ("wrong", "changed"),
        ("restored", "observed"),
    ):
        out[key] = candidates(ledger, ledger[obs])
    return {
        "run": 8634,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8624, 8633)],
        "seed": 863302,
        "sqlite": sqlite3.sqlite_version,
        "selects": 64,
        "layout": "Frozen rank, writer and zero-centered direct readout. Dated receipts remain outside the cache.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8634, "extra"), *report())
