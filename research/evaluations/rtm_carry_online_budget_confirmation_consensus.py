"""R5492. Test agreement of training subsets and path-local trust hysteresis."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_trust as prev

src, source, cache = prev.src, prev.source, prev.cache
REG = "e635a1719e7462e063a2ec8325980478f8e2730e"
LOCK = "7be007b0415ad673e2ca032d056690cdec2446b76b76ab1af1805b93dbd34b58"
DEST = source.ROOT / "rtm-autoresearch-5492-confirmation-consensus.json"
POLICIES = ("unanimous", "any", "three", "single", "always", "hold")
M = len(prev.NAMES)
P = len(POLICIES)


def train(stats, i):
    coefs = [prev.fit(stats, i)]
    for j in range(4):
        if i == j:
            continue
        sub = stats.copy()
        sub[j] = 0
        coefs.append(prev.fit(sub, i))
    return np.stack(coefs)


def decisions(votes, lag):
    if (
        votes.ndim != 3
        or votes.shape[0] != 4
        or votes.shape[-1] != len(lag)
        or votes.dtype != bool
    ):
        raise ValueError("Invalid votes")
    count = votes.sum(0)
    always = np.ones_like(votes[0])
    # A new path starts on every lag zero. Its initial state is accept.
    update = (count == 4) | (count == 0) | (lag == 0)
    last = np.maximum.accumulate(np.where(update, np.arange(len(lag)), -1), axis=1)
    if (last < 0).any():
        raise ValueError("Missing beginning")
    hold = np.take_along_axis(count, last, axis=1) != 4
    return count, np.stack([count != 4, count == 0, count < 3, ~votes[0], always, hold])


def evaluate(d, labels, context, score, q, beta):
    groups = src.side.groups(d, labels)
    totals = np.zeros((2, 20, M, P))
    freq = np.zeros((M, P, 5))
    mass = np.zeros((M, 2, 5, 2))
    cur = prev.previous(d)
    env = d["index"][0] // 128
    for _, j, delta, x, w, res in prev.paths(d, labels, context, score, q):
        gain = delta * (2 * res - delta)
        avg = w.sum(0)
        for n in [0, 6, 7, 8] if j == 0 else [j]:
            votes = np.stack(
                [prev.rates(x, row[j], n if n >= 6 else 0) < 0.5 for row in beta]
            )
            count, act = decisions(votes, d["lag"])
            totals[:, :, n] += groups @ np.einsum("urn,prn->unp", w * gain, act)
            freq[n, :, 0] += avg.sum()
            freq[n, :, 1] += np.einsum("rn,prn->p", avg, ~act)
            freq[n, :, 2] += avg[:, cur].sum()
            old = act[:, :, cur - 1]
            now = act[:, :, cur]
            freq[n, :, 3] += np.einsum("rn,prn->p", avg[:, cur], ~old & now)
            freq[n, :, 4] += np.einsum("rn,prn->p", avg[:, cur], old & ~now)
            for z, wt in enumerate((avg, avg * gain)):
                mass[n, :, :, z] += np.bincount(
                    (count + 5 * env).ravel(), wt.ravel(), minlength=10
                ).reshape(2, 5)
    return totals, freq, mass


def report(root, folder):
    assert source.sha(prev.DEST) == LOCK and source.sha(src.DEST) == prev.LOCK
    prior = json.loads(prev.DEST.read_text())
    assert source.sha(src.refresh.DEST) == json.loads(src.DEST.read_text())["reads"]
    assert source.sha(source.DEST) == src.refresh.LOCK
    meta, _, _, labs, load = src.side.dataset(root)
    stats = np.asarray(prior["moments"])
    beta = np.stack([train(stats, i) for i in range(4)])
    np.testing.assert_array_equal(beta[:, 0], prior["beta"])
    out = np.zeros((4, 2, 2, 20, M, P))
    freq = np.zeros((M, P, 5))
    vote = np.zeros((M, 2, 5, 2))
    with np.load(source.DEST) as z, np.load(src.refresh.DEST) as v:
        for i in range(4):
            scores = v[f"scores{i}"]
            for t in range(2):
                data = load(i, t)
                context = prev.current(
                    z[f"index{i}"], z[f"gate{i}"], z[f"steps{i}"], t, data
                )
                q = cache.read(folder, prior["manifest"], f"trust{i}-{t}.npz")["q"]
                out[i, t], f, b = evaluate(data, labs[i], context, scores, q, beta[i])
                freq += f
                vote += b
            print(i, flush=True)
    den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    blocks = out[..., :8, :, :].reshape(4, 2, 2, 2, 4, M, P).transpose(
        0, 3, 1, 2, 4, 5, 6
    ) / (32 * 64)
    guards = (
        out[..., 8:, :, :].sum(0).reshape(2, 2, 2, 6, M, P).transpose(2, 0, 1, 3, 4, 5)
        / den[:, None, None, :, None, None]
    )
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    means = blocks.mean((0, 1, 2, 3, 4))
    env = blocks.mean((0, 2, 3, 4))
    errors = {
        k: float(abs(new[..., [3, 4]] - np.asarray(prior[k])[..., [0, 2]]).max())
        for k, new in [("blocks", blocks), ("guards", guards), ("harm", harm)]
    }
    assert max(errors.values()) < 1e-12
    np.testing.assert_allclose(freq[:, 3], prior["counts"], rtol=1e-12, atol=1e-12)
    contrib = vote[..., 1] / (4 * 4 * 128 * 64)
    np.testing.assert_allclose(contrib.sum(2).T, env[:, :, 4], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        contrib[:, :, :4].sum(2).T, env[:, :, 0], rtol=0, atol=1e-12
    )
    diff = means[0, 0] - np.r_[means[0, 3:5], means[1:, 0], means[3, 4], meta["target"]]
    return {
        "run": 5492,
        "registration": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "names": prev.NAMES,
        "policies": POLICIES,
        "windows": meta["windows"],
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "harm": harm.tolist(),
        "means": means.tolist(),
        "byEnvironment": env.tolist(),
        "counts": freq.tolist(),
        "beta": beta.tolist(),
        "errors": errors,
        "vote": vote.tolist(),
        "contributions": contrib.tolist(),
        "ignored": (freq[:, :, 1] / freq[:, :, 0]).tolist(),
        "return": (freq[:, :, 3] / freq[:, :, 2]).tolist(),
        "drop": (freq[:, :, 4] / freq[:, :, 2]).tolist(),
        "axes": {
            **{k: prior["axes"][k] for k in ["blocks", "guards", "means"]},
            "counts": "name policy (total,ignored,transitions,return,drop)",
            "beta": "excludedPanel trainingSubset firstSixNames feature",
            "vote": "name environment rejectCount (mass,gainSum)",
            "contributions": "name environment rejectCount",
        },
        "vs": ["single", "always", *prev.NAMES[1:], "direct2Always", "target"],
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
    doc = report(args.root, args.folder)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
