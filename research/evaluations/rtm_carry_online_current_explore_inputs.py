"""R2245. Build target-blind paired inputs, validating each observable prefix."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_explore_panel as panel
import rtm_carry_online_current_postcheck as post
import rtm_carry_online_current_prefixes as previous
import rtm_carry_online_current_scalar as scalar
import torch

inputs = previous.inputs
model = post.model
mix = post.mix
PATH = panel.PATH.with_name("rtm-autoresearch-2245-explore-inputs.npz")
SEED = 224501
FIELDS = ("x", "steps", "base", "verified", "audit", "posterior", "recovered")


def evaluate(args, slots, bits, flips, check):
    steps = np.asarray(args[3])
    original = int(bits @ (1 << np.arange(8)))
    tree = mix.tree.tree(args, slots)
    prior = mix.priors()[-1]
    main = mix.integrate(tree, steps[None], prior[None])[0]
    p, branches = post.trial.paths(tree, main, 0, steps, original, flips, prior)
    prob, yes, no = post.evidence.posterior(tree, 0, steps, original ^ flips, prior)
    err = 0.0
    for j in range(8):
        left = steps[j]
        observed = np.where(((flips >> j) & 1)[:, None], no[:, j], yes[:, j])
        err = max(err, abs(observed[:, left:] - branches[1, :, j, left:]).max())
    values = {}
    for m in np.unique(flips):
        raw, _, stats = inputs.trace(args, slots, bits ^ mix.MASKS[m])
        values[m] = post.trial.run.data.features(raw), stats[:, 0]
    x, z = map(np.stack, zip(*(values[m] for m in flips), strict=True))
    if check:
        for row, j in ((0, 0), (1, 3), (6, 7)):
            ref, _ = inputs.twin.exact.filter_path(
                args, slots, bits ^ mix.MASKS[flips[row]], verified=(j, int(bits[j]))
            )
            err = max(err, abs(ref[1] - branches[1, row, j]).max())
    assert err < 1e-9
    return x, steps, p, branches[1], err, prob, z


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


def features(d):
    x, steps, flips, p = (d[k] for k in ("x", "steps", "flips", "base"))
    choices, lag, wrong = post.select(x, float(d["cut"]), steps, flips)
    idx = (np.arange(len(x))[:, None], np.arange(9), choices.clip(min=0))
    q = np.where(lag >= 0, d["verified"][idx], p)
    u = np.where(lag >= 0, d["posterior"][idx], 0.0)
    v, use = post.features(x, choices, lag, wrong, p, q, u, d["recovered"])
    start = np.where(choices >= 0, steps[np.arange(len(x))[:, None], idx[2]], 64)
    return {
        "x": v,
        "use": use,
        "keep": q,
        "base": p,
        "choices": choices,
        "wrong": wrong,
        "start": start,
    }


def verify(d):
    assert str(d["source"]) == model.sha(panel.PATH)
    assert str(d["training"]) == scalar.LOCK
    assert float(d["cut"]) == float(post.load(scalar.LOCK)["cut"])
    with patch.object(previous, "SEED", SEED):
        previous.verify(d)
    data = features(d)
    for name in ("x", "use", "keep"):
        assert (
            inputs.twin.prior.prefix.audit(
                data[name].astype(float), d["steps"], d["flips"]
            )[1]
            < 1e-10
        )
    assert np.isfinite(data["x"]).all() and abs(data["x"]).max() < 1 + 1e-9
    np.testing.assert_array_equal(
        data["keep"][~(data["start"][..., None] + 2 <= np.arange(64))],
        data["base"][~(data["start"][..., None] + 2 <= np.arange(64))],
    )
    return data


def run(folder=None, precompute=False):
    saved = None if precompute else panel.b.fresh.read(panel.PATH)
    if saved:
        assert saved["run"] == 2244 and saved["priorCount"] == 307456
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    hazard = panel.prior.training_hazard()
    flips = post.trial.old.data.sample(256, SEED)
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
            cut=post.load(scalar.LOCK)["cut"],
            source=np.array(model.sha(panel.PATH)),
            training=np.array(scalar.LOCK),
        )
        data = verify(doc)
        print(
            "active",
            data["use"].sum(),
            "histories",
            data["use"].any((1, 2)).sum(),
            flush=True,
        )
        model.save(PATH, doc)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--precompute", type=Path)
    args = parser.parse_args()
    run(args.precompute or args.folder, args.precompute is not None)
