"""R1162–63. Target-free auxiliary audit plans on the two R1044 timing cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_history_repair_score as repair
import rtm_age_panel_trial as trial
import torch

test, study, task = repair.test, repair.study, repair.task
audit, swap = task.audit, task.swap
bit = task.prev.bit
seal = trial.seal
DIRECT = test.root / "rtm-autoresearch-1162-plans.json.gz"
INTERNAL = test.root / "rtm-autoresearch-1163-plans.json.gz"
SEAL = test.root / "rtm-autoresearch-1163-commitment.json"


def signals(x, base, internal):
    if not internal:
        data = test.b.fresh.read(test.direct.PATH)
        assert test.digest(data) == test.prior.trial.FROZEN
        return {n: test.reread(n, row, x) for n, row in data["outputs"].items()} | {
            "off": np.zeros(16384)
        }
    out = {}
    log = test.prior.log_change(x).reshape(-1, 64)
    for m in seal.MODELS:
        raw = test.b.fresh.read(seal.raw(1044, m))
        v, meta = seal.verify(m, raw, seal.raw(1041, m))
        assert meta["valid"]
        for k in ("currentOnly", "retracted", "removed", "restored"):
            expected = v["residual"] if k == "restored" else np.zeros(16384)
            np.testing.assert_array_equal(bit.bits(log, v[k]), bit.bits(log, expected))
            ref = seal.panel.forecast(x, expected) if k == "restored" else base
            np.testing.assert_allclose(
                seal.panel.forecast(x, v[k]), ref, rtol=0, atol=1e-6
            )
        out[m] = v["residual"]
    return out


def streams(x, seed):
    high = float(2 * x[0, -1, 2:8].sum())
    d0, d1, _, _ = study.curve.endpoints(x, np.zeros(4096), high)
    bf = (d1 / d0).reshape(64, 64)[:, -1]
    values = audit.evidence(bf)
    for s in range(seed, seed + 32):
        idx = np.random.default_rng(s).permutation(64)
        w = audit.PRIOR
        for order in idx.reshape(2, 32):
            past, after = order[:16], order[16:]
            first = values[past]
            later = values[after]
            yield s, past, after, w, first, later
            w = audit.replay(w, values[order])[0]


def dynamics(w, x, later):
    # Correct only if the audited value has exactly one partner.
    obs = x[swap.INDEX]
    states = audit.replay(w, np.concatenate([x[None], obs]))[0]
    rates = audit.replay(states, np.broadcast_to(later, (len(states), 16, 2)))[2]
    assert rates.shape == (121, 16)
    match = np.stack(
        [((obs == x[j, None, :]).all(-1).sum(-1) == 1) for j in (swap.I, swap.J)],
        axis=1,
    )
    if match.all():
        for j in (swap.I, swap.J):
            fixed, _ = task.repair(obs, j, x[j])
            np.testing.assert_array_equal(fixed, np.broadcast_to(x, obs.shape))
    return rates, match


def predictions(params, rates, after):
    ids = 64 * after[:, None] + np.arange(64)
    p = study.curve.value(tuple(v[ids] for v in params), rates[..., None])
    assert p.shape == (121, 16, 64) and p.min() >= 0 and p.max() <= 1
    return p


def cohort(x, rows, seed, table):
    z = test.prior.log_change(x).reshape(64, 64)
    high = float(2 * x[0, -1, 2:8].sum())
    links = {name: bit.bits(z, s) for name, s in rows.items()}
    params = {name: study.curve.endpoints(x, s, high) for name, s in rows.items()}
    blocks = []
    for s, past, after, w, first, later in streams(x, seed):
        rates, match = dynamics(w, first, later)
        data = {}
        for name, linked in links.items():
            choices = bit.choose(first, linked, past, table)
            choices["uniform"] = np.full((120, 16), 1 / 16)
            data[name] = {
                "choices": {k: v.tolist() for k, v in choices.items()},
                "forecast": study.sha(predictions(params[name], rates, after)),
            }
        blocks.append(
            {
                "seed": s,
                "past": past.tolist(),
                "after": after.tolist(),
                "unique": match.tolist(),
                "rates": rates.tolist(),
                "models": data,
            }
        )
    return {"blocks": blocks, "bits": {k: v.tolist() for k, v in links.items()}}


def prepare(internal=False):
    obs, items, x, base = seal.inputs()
    assert x.shape == (8, 32, 64, 16)
    rows = signals(x, base, internal)
    if not internal:
        for name, s in rows.items():
            label = "age_both" if name == "off" else name
            np.testing.assert_allclose(
                seal.panel.forecast(x, s),
                [v["predictions"][label] for v in items],
                atol=1e-12,
                rtol=0,
            )
    table = swap.inputs()[0]
    panels = {}
    for k, start, seed in (("usual", 0, 116200), ("shifted", 4, 116300)):
        ids = np.arange(start * 32, (start + 4) * 32)
        mask = np.asarray(
            [v["matched"] for v in items[start : start + 4]], bool
        ).reshape(-1)
        ids = ids[mask]
        assert len(ids) == 64
        selected = {n: s.reshape(256, 64)[ids].ravel() for n, s in rows.items()}
        panels[k] = cohort(x.reshape(256, 64, 16)[ids], selected, seed, table) | {
            "indices": ids.tolist()
        }
    return {
        "run": 1163 if internal else 1162,
        "input": seal.transfer.DIGEST,
        "observations": test.digest(obs),
        "table": table.tolist(),
        "panels": panels,
    }


def files():
    folder = Path(__file__).resolve().parent
    extra = [
        folder / f"rtm_age_{k}.py"
        for k in (
            "history_panel",
            "history_panel_score",
            "history_repair_score",
            "history_repair",
            "history_bit_score",
            "history_bit",
            "history_swap_score",
            "history_swap",
            "history_sign",
            "history_match",
            "history_audit",
            "stream_score",
            "stream",
            "rate_ceiling",
            "transport_score",
            "transport",
            "bound_score",
            "bound",
        )
    ]
    return [*seal.paths(), seal.SEAL, DIRECT, INTERNAL, *extra]


def manifest(main):
    paths = files()
    data = {"main": main, "files": {p.name: seal.sha(p) for p in paths}}
    assert len(paths) == len(data["files"])
    return {"commitment": test.digest(data), "data": data}


def create(internal):
    assert not any(seal.target(v).exists() for v in seal.panel.VERSIONS)
    path = INTERNAL if internal else DIRECT
    assert not path.exists()
    if internal:
        _, models, main = seal.load()
        assert all(m["valid"] for m in models.values())
        assert test.b.fresh.read(DIRECT) == prepare()
    doc = prepare(internal)
    test.b.fresh.write(path, doc)
    assert test.b.fresh.read(path) == doc
    print(path.name, test.digest(doc))
    if internal:
        record = manifest(main)
        with SEAL.open("x") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
        print(record["commitment"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--internal", action="store_true")
    create(parser.parse_args().internal)
