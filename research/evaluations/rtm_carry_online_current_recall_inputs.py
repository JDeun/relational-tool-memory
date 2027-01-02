"""R2391. Rebuild the eight options without access to trial outcomes."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_prefixes as previous
import rtm_carry_online_current_recall as memory
import rtm_carry_online_current_recall_panel as panel
import torch

trial = previous.trial
model = previous.model
inputs = previous.inputs
PATH = panel.PATH.with_name("rtm-autoresearch-2391-recall-inputs.npz")
SEED = 239101
FIELDS = ("x", "steps", "base", "verified", "audit", "grid")


def evaluate(args, slots, bits, flips, check):
    x, steps, base, branches, err = previous.evaluate(args, slots, bits, flips, check)
    original = int(bits @ (1 << np.arange(8)))
    tree = trial.mix.tree.tree(args, slots)
    grid, errors = memory.prefix(
        tree, trial.mix.priors()[-1], 0, steps, original ^ flips
    )
    for t in range(4):
        for j in range(t + 1):
            e, a, b, _ = grid[:, t, j].T
            np.testing.assert_allclose(
                (1 - e) * a + e * b, base[:, steps[t]], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                np.where((flips >> j) & 1, b, a),
                branches[:, j, steps[t]],
                atol=1e-12,
                rtol=0,
            )
    return x, steps, base, branches, max(err, errors.max()), grid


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
    v = d["grid"]
    assert v.shape == (256, 9, 4, 4, 4) and np.isfinite(v).all()
    for t in range(4):
        keys = (np.arange(256)[:, None] * 16 + d["flips"] % (2 ** (t + 1))).ravel()
        _, first, idx = np.unique(keys, return_index=True, return_inverse=True)
        rows = v[:, :, t].reshape(len(keys), -1)
        np.testing.assert_array_equal(rows, rows[first][idx.ravel()])
    with patch.object(previous, "SEED", SEED):
        previous.verify(d)


def run(folder=None, precompute=False):
    saved = None if precompute else panel.b.fresh.read(panel.PATH)
    if saved:
        assert saved["run"] == 2390 and saved["priorCount"] == 340224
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
