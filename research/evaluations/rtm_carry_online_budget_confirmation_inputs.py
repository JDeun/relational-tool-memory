"""R5436–5439. Cache causal forecasts before access to any fresh targets."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_panel as panels
import rtm_carry_online_current_spread_inputs as shared
import torch

SEEDS = tuple(range(543601, 543605))
model = shared.model
sha = model.sha
FIELDS = shared.FIELDS


def path(i):
    return panels.ROOT / f"rtm-autoresearch-{5436 + i}-replication-inputs.npz"


def verify(i, d):
    with (
        patch.object(shared, "panel", panels.panel(i)),
        patch.object(shared, "SEED", SEEDS[i]),
    ):
        shared.verify(d)


def wait_for(file, wait):
    end = monotonic() + wait
    while not file.exists() and monotonic() < end:
        sleep(2)
    assert file.exists()
    if wait:
        sleep(1)


def run(i, folder, wait):
    src = panels.panel(i)
    b = src.b
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    hazard = src.prior.training_hazard()
    flips = shared.trial.old.data.sample(256, SEEDS[i])
    blocks = []
    keys = []
    with patch.object(src.prior, "fresh", src.fresh):
        for j, v in enumerate(src.fresh.VERSIONS):
            file = folder / f"r{v}-group-31.json.gz"
            if not src.PATH.exists():
                wait_for(file, wait)
            if src.PATH.exists():
                entry = b.fresh.read(src.PATH)["entries"][j]
            else:
                entry = {
                    "version": v,
                    "data": b.fresh.read(folder / f"r{v}-unlabelled.json.gz"),
                    "checks": [
                        b.fresh.read(folder / f"r{v}-group-{n}.json.gz")
                        for n in range(32)
                    ],
                }
            assert entry["version"] == v
            item = src.prior.checked(entry, weights, hazard)
            key = src.digest(item)
            keys.append(key)
            part = flips[32 * j : 32 * j + 32]
            cache = folder / f"r{v}-prediction-cache.npz"
            if cache.exists():
                with np.load(cache) as f:
                    assert str(f["key"]) == key and str(f["code"]) == sha(
                        Path(__file__)
                    )
                    np.testing.assert_array_equal(f["flips"], part)
                    batch = {k: f[k] for k in FIELDS}
            else:
                batch = shared.cohort(item, weights, hazard, part)
                model.save(
                    cache,
                    {
                        **batch,
                        "flips": part,
                        "code": np.array(sha(Path(__file__))),
                        "key": np.array(key),
                    },
                )
            blocks.append(batch)
            print(v, key, flush=True)
    wait_for(src.PATH, wait)
    doc = b.fresh.read(src.PATH)
    assert doc["run"] == 5432 + i and doc["priorCount"] == 880896 + 16384 * i
    assert [src.digest(item) for item in doc["entries"]] == keys
    data = {k: np.concatenate([x[k] for x in blocks]) for k in FIELDS}
    data.update(flips=flips, source=np.array(sha(src.PATH)))
    verify(i, data)
    if path(i).exists():
        with np.load(path(i)) as f:
            for k, x in data.items():
                np.testing.assert_array_equal(x, f[k])
    else:
        model.save(path(i), data)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--panel", type=int, choices=range(4))
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for index in range(4) if args.panel is None else [args.panel]:
        run(index, args.folder, args.wait)
