"""R5140-5144. Replay the third archive as per-observation action moments."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_conditional as conditional
import rtm_carry_online_budget_gate_damping as parent
import torch

REG = "5f65c6a5eb3d239c7d38cbc00126de17710ea2ef"
fit = conditional.fit
data = fit.data
t = fit.t
trial, forecast, seal = parent.trial, parent.forecast, parent.seal
SERIES = (4540, 4920, 5124)


def path(n, folder=t.ROOT):
    assert 0 <= n < 12
    if n < 8:
        return data.path(n)
    return folder / f"rtm-autoresearch-{5132 + n}-gate-archive.npz"


def primary():
    assert seal.sha(parent.strength.SOURCE) == parent.LOCK
    return json.loads(parent.strength.SOURCE.read_text())


def build(folder):
    ref = primary()
    items, key, docs = seal.load()
    assert key == ref["seal"]
    with trial.trial_context():
        head, sources, labels = trial.prior.outcomes(items, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in sources.items()} == ref["sources"]
    )
    keys = sorted(ref["means"])
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        dest = path(i + 8, folder)
        reply, _ = forecast.inputs(i, doc)
        reads = np.tanh(doc["signals"])
        values = forecast.duration.verify(i)
        x = [
            data.schedule(doc, y, masks, values, reply[s], s, keys, reads)
            for s in range(2)
        ]
        x[1][2][:, 0] += len(x[0][0])
        common, idx, group, b, c = [np.concatenate([r[k] for r in x]) for k in range(5)]
        record = {
            "registration": REG,
            "run": 5140 + i,
            "source": parent.LOCK,
            "keys": keys,
            "read": reads,
            "arms": t.ARMS,
            "methods": data.METHODS,
            "actions": data.base.ACTIONS,
            "common": common,
            "indices": idx,
            "group": group,
            "b": b,
            "c": c,
            "audit": np.array([r[5] for r in x]),
        }
        if dest.exists():
            with np.load(dest) as z:
                assert set(z.files) == set(record)
                for k, v in record.items():
                    np.testing.assert_array_equal(z[k], v)
        else:
            with dest.open("xb") as f:
                np.savez_compressed(f, **record)
        print(i, dest.name, t.sha(dest), file=sys.stderr, flush=True)


def check(n, z, ref):
    i = n - 8
    assert str(z["source"]) == parent.LOCK and str(z["registration"]) == REG
    assert int(z["run"]) == 5140 + i
    keys = z["keys"].tolist()
    assert keys == sorted(ref["means"])
    main = np.array([k.endswith("/all") for k in keys])
    reads = z["read"]
    assert reads.shape[:3] == (3, 5, 6) and not reads[:, :, 2].any()
    assert np.isfinite(reads).all() and abs(reads).max() <= 1
    assert z["indices"].min() >= 0 and z["indices"].max() < reads.shape[3]
    assert np.linalg.eigvalsh(z["c"]).min() > -1e-12
    audit = z["audit"]
    assert (
        audit[:, 0].min() > 0 and audit[:, 1].max() < 1e-8 and audit[:, 2].max() < 1e-12
    )
    all_rows = fit.prepare(z, main)
    later = conditional.prepare(z, main)
    weights = forecast.coefficients(i)
    errors = []

    def compare(a, mode, v):
        h = forecast.METHODS.index(mode)
        target = [ref["panels"][i]["rows"][key]["means"][a][h] for key in keys]
        errors.extend(abs(v - target))

    for a in range(3):
        for mode in forecast.LEARNED:
            w = torch.from_numpy(weights[a, mode])
            v, _ = fit.evaluate(later, fit.features(later, a, mode), w)
            compare(a, mode, v)
            if mode == "internal":
                v, _ = fit.evaluate(all_rows, fit.features(all_rows, a, mode), w)
                compare(a, "immediate", v)
        for mode, j in (
            ("F", 4),
            ("odds", 5),
            ("waitF", 4),
            ("waitOdds", 5),
            ("waitOutcome", 3),
        ):
            d = later if mode.startswith("wait") else all_rows
            unit = d["b"][:, j] - d["c"][:, j, j]
            v = torch.zeros(24, dtype=torch.float64).index_add_(0, d["key"], unit)
            compare(a, mode, v.numpy())
    assert len(errors) == 24 * 3 * 17 and max(errors) < 1e-12
    return {"error": float(max(errors)), "count": len(errors), "audit": audit.tolist()}


def report(folder):
    ref = primary()
    prior = data.report(t.ROOT)
    keys = sorted(ref["means"])
    files = []
    checks = []
    for n in range(12):
        file = path(n, folder)
        h = t.sha(file)
        with np.load(file) as z:
            assert tuple(z["arms"]) == t.ARMS == forecast.CANDIDATES
            assert (
                tuple(z["methods"]) == data.METHODS
                and tuple(z["actions"]) == data.base.ACTIONS
            )
            assert z["keys"].tolist() == keys
            if n < 8:
                assert prior["items"][n]["hash"] == h
            else:
                checks.append(check(n, z, ref))
        files.append(h)
    return {
        "run": 5144,
        "registration": REG,
        "source": parent.LOCK,
        "files": files,
        "checks": checks,
        "keys": keys,
        "series": SERIES,
        "methods": data.METHODS,
        "arms": t.ARMS,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=t.ROOT)
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    if args.build:
        build(args.folder)
    print(json.dumps(report(args.folder), sort_keys=True, indent=2, allow_nan=False))
