"""Fit small memories to past panels and seal ungraded query paths locally."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import rtm_qos_direct as direct
import rtm_qos_reference as outside
import torch
from rtm_qos_examples import samples
from rtm_qos_memory import coefficients, features, recent_individual, tensor, train

MODES = ("inside", "removed", "late", "flat", "short", "unsplit")
POLICIES = ("past", "fixed", "direct", "learned")


def batches(f, x, limit=256):
    return np.concatenate([f(x[i : i + limit]) for i in range(0, len(x), limit)])


def as_index(p):
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or p.dtype.kind not in "iu"
        or (p < 0).any()
        or (p >= 8).any()
        or (p[:, 0] >= p[:, 1]).any()
    ):
        raise ValueError("expected two sorted distinct probes")
    return torch.as_tensor(p, dtype=torch.long)


def ask(pool, p):
    as_index(p)
    if pool.shape != (len(p), 8):
        raise ValueError("wrong pool")
    return np.take_along_axis(pool, p, axis=1)


def state_digest(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(state[name].contiguous().numpy().tobytes())
    return digest.digest()


def model_read(model, h, candidates):
    state = tensor(features(h))
    idx = model.choose(state)
    obs = ask(candidates, idx.numpy())
    pred = model(state, idx, torch.tensor(obs)).numpy()
    return pred, state_digest(state), idx.numpy()


def distort(h, wrong, direction):
    result = h.copy()
    i = np.arange(len(h))
    times = 11 - np.isfinite(h[i, :, wrong][:, ::-1]).argmax(1)
    result[i, times, wrong] += np.log(8.0) * direction
    return result


def suspect(h):
    i = np.arange(len(h))[:, None]
    j = np.arange(4)[None, :]
    subset = h[:, :, :4].copy()
    t = 11 - np.isfinite(subset[:, ::-1, :]).argmax(1)
    suspect = subset[i, t, j].copy()
    subset[i, t, j] = np.nan
    typical = np.nanmedian(subset, 1)
    deviation = np.nanmedian(abs(subset - typical[:, None, :]), 1)
    return np.argmax(abs(suspect - typical) / np.maximum(0.03, deviation), axis=1)


def repair(model, h, candidates, wrong, direction):
    # All edits below are in a separate diagnostic. No current target is consulted.
    i = np.arange(len(h))
    polluted = distort(h, wrong, direction)
    chosen = suspect(polluted)
    checked = polluted.copy()
    checked[i, :, chosen] = h[i, :, chosen]
    original = model_read(model, h, candidates)
    incorrect = model_read(model, polluted, candidates)
    audited = model_read(model, checked, candidates)
    restored = polluted.copy()
    restored[i, :, wrong] = h[i, :, wrong]
    corrected = model_read(model, restored, candidates)
    revoked = model_read(model, distort(restored, wrong, direction), candidates)
    reapplied = model_read(model, restored.copy(), candidates)

    def equal(a, b):
        return (
            a[1] == b[1] and np.array_equal(a[2], b[2]) and np.array_equal(a[0], b[0])
        )

    if not (
        equal(original, corrected)
        and equal(incorrect, revoked)
        and equal(original, reapplied)
    ):
        raise ValueError("restoration mismatch")
    if not np.array_equal(
        audited[0], np.where((wrong == chosen)[:, None], original[0], incorrect[0])
    ):
        raise ValueError("audit status mismatch")
    return {
        "bad": incorrect[0],
        "audited": audited[0],
        "restored": corrected[0],
        "hit": wrong == chosen,
        "switch": np.any(original[2] != incorrect[2], axis=1),
        "restored_all": np.ones(len(h), dtype=bool),
    }


@torch.no_grad()
def test_block(h, candidates, models, wrong, direction):
    original = features(h)
    state = tensor(original)
    short = tensor(recent_individual(h, original))
    net = models["inside"]
    w = coefficients(net)
    fixed = np.tile([0, 1], (len(h), 1))
    probes = {
        "past": fixed,
        "fixed": fixed,
        "direct": direct.choose(h),
        "learned": net.choose(state).numpy(),
    }
    out = {}
    out["outside_pick"] = outside.choose(h, w)
    _, trust = net.relation(state)
    out["trust"] = trust.mean((1, 2)).numpy()
    out["drift"] = state["edge"][:, :, :, 3].mean((1, 2)).numpy()
    for scope, idx in probes.items():
        obs = (
            ask(candidates, idx) if scope != "past" else np.full((len(idx), 2), np.nan)
        )
        seen = torch.tensor(obs)
        pos = as_index(idx)
        results = direct.predict(h, idx, obs)
        results["reference"] = outside.predict(h, idx, obs, w)
        for name, model in models.items():
            results[name] = model(
                short if name == "short" else state, pos, seen
            ).numpy()
        for mode in ("erase", "reverse"):
            results[mode] = net(state, pos, seen, mode).numpy()
        if not all(
            v.shape == (len(idx), 4) and np.isfinite(v).all() for v in results.values()
        ):
            raise ValueError("invalid predictions")
        out[scope + "_pick"] = idx
        out[scope + "_obs"] = obs
        for key, value in results.items():
            out[scope + "_" + key] = value
    out.update(repair(net, h, candidates, wrong, direction))
    assert np.array_equal(out["restored"], out["learned_inside"])
    return out


def fit(data, seed):
    original = features(data["h"])
    state = tensor(original)
    short = tensor(recent_individual(data["h"], original))
    direct_picks = batches(direct.choose, data["h"])
    targets = torch.tensor(np.log(data["targets"]))
    pool = torch.tensor(data["candidates"])
    models = {}
    payload = {}
    for mode in MODES:
        net, loss = train(
            short if mode == "short" else state, targets, pool, direct_picks, seed, mode
        )
        models[mode] = net
        payload["loss_" + mode] = loss
        payload.update(
            {"coef_" + mode + "_" + k: v for k, v in coefficients(net).items()}
        )
    return models, payload


def run(path, repeat, destination):
    if repeat not in (0, 1):
        raise ValueError("repeat")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    seed = 506102001 + repeat
    training = samples(source, repeat, True)
    models, payload = fit(training, seed)
    payload["counts"] = np.array([seed, len(training["h"])])
    del training
    test = samples(source, repeat, False)
    # Cut the targets out of the prediction API.
    h, pool = test["h"], test["candidates"]
    del test
    gen = np.random.default_rng(506103001 + repeat)
    wrong = gen.integers(4, size=len(h))
    direction = gen.choice([-1, 1], size=len(h))
    parts = []
    for j in range(0, len(h), 256):
        sl = slice(j, j + 256)
        parts.append(test_block(h[sl], pool[sl], models, wrong[sl], direction[sl]))
    for key in parts[0]:
        payload[key] = np.concatenate([b[key] for b in parts], axis=0)
    with Path(destination).open("xb") as f:
        np.savez_compressed(f, **payload)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
