"""R5491. Cross-fit a binary trust decision on the R5489 frozen Qwen writes."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_revision as src
import torch

source, cache = src.source, src.cache
REG = "2f0aec8c537f26365eb73aa8561e51983bc043bb"
LOCK = "3d6c7b631b8eb859092d12050f7fa41d022475d93cb2d1df164a32d18c4a0c62"
DEST = source.ROOT / "rtm-autoresearch-5491-confirmation-trust.json"
NAMES = (
    "internal",
    "direct",
    "off",
    "direct2",
    "internalCommon",
    "directCommon",
    "removed",
    "left",
    "right",
)
POLICIES = ("binary", "soft", "always")
READS = (1, 6, 10, 11)
PENALTY = 0.05


def capture(t, panel, d, labels, index, score, params):
    old = src.blend
    found = []

    def observe(*args):
        pred = old(*args)
        found.append(pred)
        return pred

    with patch.object(src, "blend", observe):
        src.evaluate(t, panel, d, labels, index, score, params)
    q = np.stack(found).reshape(5, 11, 3, -1)
    np.testing.assert_array_equal(q[:, 10], d["pred"][0, :, :, 1])
    return np.concatenate([q[:, [1, 6, 10]], d["pred"][0, :, :, 2][:, None]], axis=1)


def current(index, gate, steps, t, d):
    h, b, k = d["index"]
    due = steps[h, 5] + 2
    later = steps[h, 6]
    active = ((later > due) & (later <= k)).astype(int)
    np.testing.assert_array_equal(k - due, d["lag"])
    chosen = (active, t, h, b)
    start = (0, t, h, b)
    return index[start], index[chosen], gate[start], gate[chosen], active


def features(d, context, signal, q):
    first, now, u, v, active = context
    p = d["first"]
    delta = q - p
    common = np.stack(
        np.broadcast_arrays(
            np.ones_like(p),
            abs(2 * p - 1),
            np.tanh(20 * abs(delta)),
            np.sign(p - 0.5) * np.sign(delta),
            np.tanh(d["lag"] / 8),
            np.tanh(d["log"] / 2),
            active,
            u,
            v,
            v - u,
        ),
        -1,
    )
    if signal is None:
        return np.pad(common, ((0, 0), (0, 0), (0, 4)))
    a = np.tanh(signal[:, first])
    b = np.tanh(signal[:, now])
    return np.concatenate([common, b, b - a], -1)


def paths(d, labels, context, score, q):
    p = d["first"]
    h, _, k = d["index"]
    res = labels["y"][h, k].astype(float) - p
    for s in range(5):
        w = d["mass"][s].transpose(0, 2, 1) * (d["weight"] / 5)
        for j in range(6):
            col = j % 4
            signal = score[1, :, s, j] if j < 2 else None
            x = features(d, context, signal, q[s, col])
            yield s, j, q[s, col] - p, x, w, res


def moments(*args):
    stats = np.zeros((6, 14, 15))
    for _, j, d, x, w, res in paths(*args):
        design = (x * d[..., None]).reshape(-1, 14)
        a = design.T * (w.sum(0).ravel() / 4)
        stats[j, :, :14] += a @ design
        stats[j, :, 14] += a @ (res - d).ravel()
    return stats


def fit(stats, i):
    if len(stats) != 4 or i not in range(4):
        raise ValueError("Invalid fold")
    training = np.delete(stats, i, axis=0).sum(0)
    if not np.isfinite(training).all():
        raise ValueError("Bad training panel")
    gram = training[:, :, :14] + PENALTY * np.eye(14)
    beta = np.linalg.solve(gram, training[:, :, 14:])
    np.testing.assert_allclose(gram @ beta, training[:, :, 14:], rtol=0, atol=1e-12)
    return beta[..., 0]


def previous(d):
    h, b, k = d["index"]
    code = np.ravel_multi_index((h, b, k), (256, 9, 64))
    if not (np.diff(code) > 0).all():
        raise ValueError("Expected unique chronological paths")
    cur = np.flatnonzero(d["lag"] > 0)
    if (
        (cur == 0).any()
        or not (code[cur] - code[cur - 1] == 1).all()
        or not (k[cur] > 0).all()
    ):
        raise ValueError("Missing previous request")
    return cur


def rates(x, beta, intervention=0):
    if intervention == 0:
        return 1 + x @ beta
    common = 1 + x[..., :10] @ beta[:10]
    return (
        common
        if intervention == 6
        else common
        + np.roll(x[..., 10:], -1 if intervention == 7 else 1, axis=0) @ beta[10:]
    )


def evaluate(data, labels, context, score, q, beta):
    selectors = src.side.groups(data, labels)
    total = np.zeros((2, 20, len(NAMES), 3))
    freq = np.zeros((len(NAMES), 5))
    cur = previous(data)
    for _, j, d, x, w, res in paths(data, labels, context, score, q):
        for n in [0, 6, 7, 8] if j == 0 else [j]:
            a = rates(x, beta[j], n if n >= 6 else 0)
            act = a >= 0.5
            soft = np.clip(a, 0, 2)
            delta = d * np.stack([act, soft, np.ones_like(a)])
            raw = src.side.prev.gains(data["first"], res, delta)[0]
            total[:, :, n] += selectors @ np.einsum("umn,lmn->unl", w, raw)
            avg = w.sum(0)
            was = act[:, cur - 1]
            now = act[:, cur]
            ww = avg[:, cur]
            freq[n] += [
                avg.sum(),
                avg[~act].sum(),
                ww.sum(),
                ww[~was & now].sum(),
                ww[was & ~now].sum(),
            ]
    return total, freq


@torch.no_grad()
def report(root, folder):
    assert source.sha(src.DEST) == LOCK
    prior = json.loads(src.DEST.read_text())
    assert (
        source.sha(src.refresh.DEST) == prior["reads"]
        and source.sha(source.DEST) == src.refresh.LOCK
        and source.sha(source.REFERENCE) == source.LOCK
    )
    meta, _, _, labs, load = src.side.dataset(root)
    folder.mkdir(exist_ok=True)
    params = src.setup()
    stats = np.zeros((4, 6, 14, 15))
    hashes = {}
    outs = np.zeros((4, 2, 2, 20, len(NAMES), 3))
    freq = np.zeros((len(NAMES), 5))
    with (
        np.load(source.DEST) as z,
        np.load(source.REFERENCE) as refs,
        np.load(src.refresh.DEST) as v,
    ):

        def pack(i, t, d):
            return current(z[f"index{i}"], z[f"gate{i}"], z[f"steps{i}"], t, d)

        for i in range(4):
            panel = src.inputs(i, z, refs)
            score = v[f"scores{i}"]
            for t in range(2):
                d = load(i, t)
                q = capture(t, panel, d, labs[i], z[f"index{i}"], score, params)
                name = f"trust{i}-{t}.npz"
                hashes[name] = cache.digest({"q": q})
                if not (folder / name).exists():
                    np.savez_compressed(folder / name, q=q)
                stats[i] += moments(d, labs[i], pack(i, t, d), score, q)
            print("training", i, flush=True)
        beta = np.stack([fit(stats, i) for i in range(4)])
        for i in range(4):
            score = v[f"scores{i}"]
            for t in range(2):
                d = load(i, t)
                q = cache.read(folder, hashes, f"trust{i}-{t}.npz")["q"]
                outs[i, t], counts = evaluate(
                    d, labs[i], pack(i, t, d), score, q, beta[i]
                )
                freq += counts
            print("test", i, flush=True)
    den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    blocks = outs[..., :8, :, :].reshape(4, 2, 2, 2, 4, len(NAMES), 3).transpose(
        0, 3, 1, 2, 4, 5, 6
    ) / (32 * 64)
    guards = (
        outs[..., 8:, :, :]
        .sum(0)
        .reshape(2, 2, 2, 6, len(NAMES), 3)
        .transpose(2, 0, 1, 3, 4, 5)
        / den[:, None, None, :, None, None]
    )
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    means = blocks.mean((0, 1, 2, 3, 4))
    np.testing.assert_allclose(
        guards[:, :, :, 0].mean((0, 1, 2)), means, rtol=0, atol=1e-12
    )
    errors = {
        k: float(abs(new[..., :4, 2] - np.asarray(prior[k])[..., list(READS)]).max())
        for k, new in [("blocks", blocks), ("guards", guards)]
    }
    assert max(errors.values()) < 1e-12
    diff = means[0, 0] - np.r_[means[0, 2], means[1:, 0], means[3, 2], meta["target"]]
    return {
        "run": 5491,
        "registration": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "manifest": hashes,
        "windows": meta["windows"],
        "policies": POLICIES,
        "names": NAMES,
        "penalty": PENALTY,
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "harm": harm.tolist(),
        "means": means.tolist(),
        "byEnvironment": blocks.mean((0, 2, 3, 4)).tolist(),
        "byPanel": blocks.mean((1, 2, 3, 4)).tolist(),
        "counts": freq.tolist(),
        "ignored": (freq[:, 1] / freq[:, 0]).tolist(),
        "return": (freq[:, 3] / freq[:, 2]).tolist(),
        "drop": (freq[:, 4] / freq[:, 2]).tolist(),
        "beta": beta.tolist(),
        "moments": stats.tolist(),
        "errors": errors,
        "axes": {
            "blocks": "panel environment schedule error family name policy",
            "guards": "environment schedule error window name policy",
            "means": "name policy",
            "beta": "excludedPanel firstSixNames feature",
            "counts": "name (total,ignored,transitions,return,drop)",
        },
        "vs": ["always", *NAMES[1:], "direct2Always", "target"],
        "difference": diff.tolist(),
        "pass": bool((diff > 0).all() and not harm[0, 0]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    doc = report(args.root, args.folder)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
