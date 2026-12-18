"""R2173. Build independent observable prefixes and all delayed verification branches."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_panel as panel
import rtm_carry_online_current_verified as trial
import torch

model = trial.model
mix = trial.mix
inputs = trial.inputs
PATH = panel.PATH.with_name("rtm-autoresearch-2173-prefixes.npz")
SEED = 217301


def from_receipts(folder, v, weights, hazard, deadline):
    # Only reuse completed non-target receipts from R2172.
    path = folder / f"r{v}-unlabelled.json.gz"
    checks = [folder / f"r{v}-group-{j}.json.gz" for j in range(32)]
    while not all(p.exists() for p in [path, *checks]):
        if monotonic() >= deadline:
            raise TimeoutError(v)
        sleep(2)
    sleep(1)
    item = {
        "version": v,
        "data": panel.b.fresh.read(path),
        "checks": [panel.b.fresh.read(p) for p in checks],
    }
    return panel.prior.checked(item, weights, hazard)


def evaluate(args, slots, bits, flips, check):
    steps = np.asarray(args[3])
    original = int(bits @ (1 << np.arange(8)))
    tree = mix.tree.tree(args, slots)
    prior = mix.priors()[-1]
    main = mix.integrate(tree, steps[None], prior[None])[0]
    base, branches = trial.paths(tree, main, 0, steps, original, flips, prior)
    values = {}
    for mask in np.unique(flips):
        raw, _, _ = inputs.trace(args, slots, bits ^ mix.MASKS[mask])
        values[mask] = trial.run.data.features(raw)
    x = np.stack([values[m] for m in flips])
    err = 0.0
    if check:
        for row, j in ((0, 0), (1, 3), (6, 7)):
            ref, _ = inputs.twin.exact.filter_path(
                args, slots, bits ^ mix.MASKS[flips[row]], verified=(j, int(bits[j]))
            )
            err = max(err, abs(ref[1] - branches[1, row, j]).max())
    return x, steps, base, branches[1], err


def verify(d):
    x, steps, base, branches, flips = (
        d[k] for k in ("x", "steps", "base", "verified", "flips")
    )
    assert x.shape == (256, 9, 8, 2, 8) and np.max(abs(x)) <= 1 + 1e-10
    assert base.shape == (256, 9, 64) and branches.shape == (256, 9, 8, 64)
    assert np.all(np.diff(steps) > 0) and 0 <= steps.min() <= steps.max() < 64
    assert d["audit"].shape == (256,) and d["audit"].max() < 1e-9
    np.testing.assert_array_equal(flips, trial.old.data.sample(256, SEED))
    for j in range(8):
        prefix = flips % (1 << (j + 1))
        for r in range(1, 9):
            same = prefix[:, :r] == prefix[:, r : r + 1]
            idx = np.flatnonzero(same.any(1))
            ref = same[idx].argmax(1)
            np.testing.assert_allclose(x[idx, r, j], x[idx, ref, j], atol=1e-12, rtol=0)
    for a in (base, *branches.transpose(2, 0, 1, 3)):
        assert -1e-12 <= a.min() <= a.max() <= 1 + 1e-12
        assert inputs.twin.prior.prefix.audit(a, steps, flips)[1] < 1e-10


def prepare(folder=None, wait=0):
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    hazard = panel.prior.training_hazard()
    saved = panel.b.fresh.read(panel.PATH)["entries"] if panel.PATH.exists() else None
    deadline = monotonic() + wait
    flips = trial.old.data.sample(256, SEED)
    results = []
    digests = []
    with patch.object(panel.prior, "fresh", panel.fresh):
        for i, v in enumerate(panel.fresh.VERSIONS):
            item = (
                saved[i]
                if saved
                else from_receipts(folder, v, weights, hazard, deadline)
            )
            assert item["version"] == v
            digests.append(panel.digest(item))
            for j, _, args, _ in panel.prior.histories(item, weights, hazard):
                assert len(results) == 32 * i + j
                checks = item["checks"][j]
                slots = np.array([r["branch"] for r in checks])
                bits = np.array([r["bit"] for r in checks], int)
                results.append(evaluate(args, slots, bits, flips[len(results)], j == 0))
            print(v, len(results), digests[-1], flush=True)
    while not panel.PATH.exists() and monotonic() < deadline:
        sleep(2)
    if not saved:
        sleep(1)
    doc = panel.b.fresh.read(panel.PATH)
    assert doc["run"] == 2172 and doc["priorCount"] == 291072
    assert digests == [panel.digest(item) for item in doc["entries"]]
    fields = ("x", "steps", "base", "verified", "audit")
    d = {
        k: np.stack(a) for k, a in zip(fields, zip(*results, strict=True), strict=True)
    }
    d.update(flips=flips, source=np.array(model.sha(panel.PATH)))
    verify(d)
    return d


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    assert panel.PATH.exists() or args.folder
    model.save(PATH, prepare(args.folder, args.wait))
