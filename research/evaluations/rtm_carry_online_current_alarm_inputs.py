"""R2275. Rebuild the eight options without access to trial outcomes."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_alarm_panel as panel
import rtm_carry_online_current_prefixes as previous
import torch

trial = previous.trial
model = previous.model
inputs = previous.inputs
evaluate = previous.evaluate
PATH = panel.PATH.with_name("rtm-autoresearch-2275-alarm-inputs.npz")
SEED = 227501
FIELDS = ("x", "steps", "base", "verified", "audit")


def cohort(item, weights, hazard, flips):
    results = []
    for j, _, args, _ in panel.prior.histories(item, weights, hazard):
        assert len(results) == j
        checks = item["checks"][j]
        slots = np.array([r["branch"] for r in checks])
        bits = np.array([r["bit"] for r in checks], int)
        results.append(evaluate(args, slots, bits, flips[j], j == 0))
    assert len(results) == 32
    return {
        k: np.stack(v) for k, v in zip(FIELDS, zip(*results, strict=True), strict=True)
    }


def verify(d):
    assert str(d["source"]) == model.sha(panel.PATH)
    with patch.object(previous, "SEED", SEED):
        previous.verify(d)


def run(folder=None, precompute=False):
    saved = None if precompute else panel.b.fresh.read(panel.PATH)
    if saved:
        assert saved["run"] == 2274 and saved["priorCount"] == 323840
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    hazard = panel.prior.training_hazard()
    flips = trial.old.data.sample(256, SEED)
    batches = []
    with patch.object(panel.prior, "fresh", panel.fresh):
        for i, v in enumerate(panel.fresh.VERSIONS):
            cache = folder / f"r{v}-inputs.npz" if folder else None
            part = flips[i * 32 : (i + 1) * 32]
            if precompute:
                end = monotonic() + 1800
                path = folder / f"r{v}-group-31.json.gz"
                while not path.exists() and monotonic() < end:
                    sleep(2)
                assert path.exists()
                sleep(1)
                entry = {
                    "version": v,
                    "data": panel.b.fresh.read(folder / f"r{v}-unlabelled.json.gz"),
                    "checks": [
                        panel.b.fresh.read(folder / f"r{v}-group-{j}.json.gz")
                        for j in range(32)
                    ],
                }
                item = panel.prior.checked(entry, weights, hazard)
            else:
                item = saved["entries"][i]
                assert item["version"] == v
            key = panel.digest(item)
            if cache and cache.exists():
                with np.load(cache) as f:
                    assert str(f["key"]) == key and str(f["code"]) == model.sha(
                        Path(__file__)
                    )
                    np.testing.assert_array_equal(f["flips"], part)
                    batch = {k: f[k] for k in FIELDS}
            else:
                batch = cohort(item, weights, hazard, part)
                if precompute:
                    model.save(
                        cache,
                        {
                            **batch,
                            "key": np.array(key),
                            "code": np.array(model.sha(Path(__file__))),
                            "flips": part,
                        },
                    )
            batches.append(batch)
            print(v, key, flush=True)
    if not precompute:
        doc = {k: np.concatenate([r[k] for r in batches]) for k in FIELDS}
        doc.update(
            flips=flips,
            source=np.array(model.sha(panel.PATH)),
        )
        verify(doc)
        model.save(PATH, doc)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--precompute", type=Path)
    args = parser.parse_args()
    run(args.precompute or args.folder, args.precompute is not None)
