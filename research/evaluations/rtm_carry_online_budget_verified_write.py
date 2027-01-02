"""R4638-4652. Substitute checked cause mass while preserving the release objective."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_initial_release as prior
import rtm_carry_online_budget_verified_state as state
import torch

dual = prior.dual
untied = prior.untied
model = dual.model
ROOT = state.ROOT
SEEDS = dual.train.SEEDS
TIMES = ROOT / "rtm-autoresearch-4652-verified-times.json"
ARMS = ("both", "first", "request")


def path(seed, k="both"):
    start, tag = {
        "both": (4638, "write"),
        "untied": (4643, "untied"),
        "replay": (4648, "replay"),
    }[k]
    return ROOT / f"rtm-autoresearch-{start + SEEDS.index(seed)}-verified-{tag}.npz"


def read_states():
    training = []
    tests = []
    stamps = []
    for i, n in enumerate(state.RUNS):
        with np.load(state.path(i)) as f:
            assert (
                str(f["source"]) == model.sha(state.previous(i))
                and int(f["trial"]) == n
            )
            assert f["audit"][:, :2].max() < 1e-10 and f["audit"][:, 2].sum() > 0
            a = f["state"]
            s = f["steps"]
        assert (
            a.shape == (2, 2, 256, 2, 9, 3)
            and a.min() >= 0
            and a.sum(-1).max() <= 1 + 1e-12
        )
        assert (abs(a[0] - a[1]) > 1e-12).any()
        stamps.append(model.sha(state.path(i)))
        if i < 5:
            training.append(a[1])
        else:
            tests.append((n, a, s))
    return np.stack(training), tests, stamps


def material():
    (x, keep, b, c), locks, doc = prior.prepare()
    train, tests, hashes = read_states()
    data = x.numpy().reshape(5, 2, 256, 2, 9, 2, 8).copy()
    assert np.all(data[..., 0, 0] == 1)
    d, _ = dual.fit.inputs()
    for i in range(5):
        with np.load(state.path(i)) as f:
            s = f["steps"]
            np.testing.assert_array_equal(d["arrival"][i], s[:, 5] + 2)
            np.testing.assert_array_equal(d["nextStep"][i], s[:, 6])
        for t in range(2):
            np.testing.assert_array_equal(
                keep.numpy().reshape(5, 2, 256, 2)[i, t, :, 1], s[:, 6] > s[:, 5] + 2
            )
    data[..., 0, 4:7] = train
    changed = torch.from_numpy(data.reshape(x.shape))
    assert not torch.equal(x, changed)
    pieces = []
    names = []
    features = {}
    for n, a, s in tests:
        for j, stage in enumerate(("initial", "refresh")):
            key = f"{n}_{stage}"
            use = doc[key + "_use"]
            np.testing.assert_array_equal(
                use, (np.ones(256, bool) if j == 0 else s[:, 6] > s[:, 5] + 2)
            )
            names.append(key)
            raw = doc["x"][doc[key + "_index"]].reshape(-1, 16)
            arms = np.stack([raw] * 3)
            arms[0, :, 4:7] = a[1, :, :, j][:, use].reshape(-1, 3)
            arms[1, :, 4:7] = a[0, :, :, j][:, use].reshape(-1, 3)
            features[key + "_use"] = use
            pieces.append(arms)
    # One common index. Distinct tuples are read equally often in every arm.
    triple = np.concatenate(pieces, axis=1)
    flat, idx = np.unique(
        triple.transpose(1, 0, 2).reshape(-1, 48), axis=0, return_inverse=True
    )
    tables = flat.reshape(-1, 3, 16).transpose(1, 0, 2).copy()
    np.testing.assert_array_equal(tables[:, idx.ravel()], triple)
    np.testing.assert_array_equal(tables[0, :, :4], tables[2, :, :4])
    np.testing.assert_array_equal(tables[0, :, 7:], tables[2, :, 7:])
    for n, k in zip(
        names,
        np.split(idx.ravel(), np.cumsum([p.shape[1] for p in pieces])[:-1]),
        strict=True,
    ):
        features[n + "_index"] = k
    features["x"] = tables[0]
    return ((changed, keep, b, c), [*locks, *hashes[:5]], features), tables, hashes


def prepare():
    return material()[0]


def check():
    (batch, locks, features), tables, hashes = material()
    print("rows", tables.shape, len(locks), len(hashes), flush=True)
    (x, mask, b, c), _, old = prior.prepare()
    assert all(torch.equal(a, z) for a, z in zip(batch[1:], (mask, b, c), strict=True))
    orig = x.reshape(-1, 2, 8).clone()
    orig[:, 0, 4:7] = batch[0].reshape(-1, 2, 8)[:, 0, 4:7]
    assert torch.equal(orig.reshape(x.shape), batch[0])
    for key in features:
        if key.endswith("_index"):
            np.testing.assert_array_equal(tables[2, features[key]], old["x"][old[key]])
    print("batch", dual.base.batch_key(batch), flush=True)


def train(pathname):
    with (
        patch.object(dual, "prepare", prepare),
        patch.object(dual, "output", path),
        patch.object(dual, "loss", prior.base.loss),
    ):
        dual.run(pathname)


def weights(doc):
    return {"w_" + k: doc["w_" + k] for k in dual.fit.base.FIT}


def independent(batch, x, seed, z):
    w0 = dual.initial("direct")
    start = untied.compact(w0)
    error = max(
        untied.verify(x, w0), untied.verify(batch[0][batch[1]].reshape(-1, 2, 8), w0)
    )
    prior_w = torch.from_numpy(z["w_direct"])
    original = untied.read(None, x, untied.compact(prior_w), "direct").numpy()
    replay = float(abs(original - z["scores"][1]).max())
    assert replay < 1e-10
    with (
        patch.object(dual.fit, "SEED", seed),
        patch.object(dual.previous, "loss", prior.base.loss),
        patch.object(dual, "read", untied.read),
        patch.object(dual.model.policy.policy, "initial", lambda kind: start.clone()),
    ):
        np.testing.assert_array_equal(z["order"], dual.fit.order())
        t = perf_counter()
        w, loss = dual.previous.optimize(None, batch, "direct")
        elapsed = perf_counter() - t
    t = perf_counter()
    values = torch.cat(
        [
            untied.read(None, part, torch.from_numpy(w), "direct")
            for part in x.split(256)
        ]
    ).numpy()
    duration = perf_counter() - t
    alt = np.einsum("bi,kij,bj->bk", x[:, 0].numpy(), w, x[:, 1].numpy())
    diff = float(abs(alt - values).max())
    assert diff < 1e-12 and np.isfinite(loss).all()
    model.save(
        path(seed, "untied"),
        {
            "weights": w,
            "loss": loss,
            "scores": values,
            "order": z["order"],
            "seed": seed,
            "source": np.array(model.sha(path(seed))),
            "audit": np.array([error, replay, diff]),
        },
    )
    return [elapsed, duration]


def controls(checkpoint):
    (batch, locks, _), tables, hashes = material()
    reader = model.net.Reader(Path(checkpoint))
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    with np.load(dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    timing = {}
    for i, seed in enumerate(SEEDS):
        with np.load(path(seed)) as src:
            z = dict(src)
        np.testing.assert_array_equal(z["batch"], dual.base.batch_key(batch))
        np.testing.assert_array_equal(z["training"], locks)
        dual.verify(z, tables[0], h)
        x = torch.from_numpy(tables[0].reshape(-1, 2, 8))
        timing[str(seed)] = {"untied": independent(batch, x, seed, z)}
        result = {
            "source": np.array(model.sha(path(seed))),
            "seed": seed,
            "inputs": np.array(hashes),
        }
        for j in (1, 2) if i % 2 == 0 else (2, 1):
            data = weights(z)
            clock = {"read": {}}
            dual.predict(
                reader, torch.from_numpy(tables[j].reshape(-1, 2, 8)), data, clock
            )
            dual.verify(data, tables[j], h)
            timing[str(seed)][ARMS[j]] = clock["read"]
            for field in ("scores", "audit"):
                result[ARMS[j] + "_" + field] = data[field]
        assert torch.equal(reader.base.net.ordinary(), before)
        result["ordinary"] = np.array([6, 0])
        model.save(path(seed, "replay"), result)
    with TIMES.open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "train", "controls"))
    p.add_argument("model", nargs="?")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.mode == "check":
        check()
    elif not args.model:
        p.error("checkpoint required")
    elif args.mode == "train":
        train(args.model)
    else:
        controls(args.model)
