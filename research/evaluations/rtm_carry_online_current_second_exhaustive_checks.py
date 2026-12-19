"""Cross-check partner integration against delete-one and disjoint-pair calculations."""

import json

import numpy as np
import rtm_carry_online_current_second_exhaustive as study
import torch

a = study.allpairs
trial = study.trial


def check():
    root = trial.fit.PATH.parent
    doc = json.loads(
        (root / "rtm-autoresearch-3218-second-exhaustive.json").read_text()
    )
    older = json.loads(
        (root / "rtm-autoresearch-3210-second-competition.json").read_text()
    )
    scores, gains, _ = a.load(doc["input"])
    for group in ("five", "pilot"):
        for tag, r in doc[group]["rows"].items():
            ref = older[group]["rows"][tag]
            assert abs(ref["mean"]["random"] - r["mean"]["random"]) < 1e-15
    # One-factorization of a complete graph gives 31 disjoint perfect matchings.
    ring = np.arange(32)
    seen = set()
    z = scores[0, :, 0, :32]
    gain = gains[0, 0, :32]
    full, jack, _, prob = a.group(z, gain)
    pieces = []
    values = []
    for _ in range(31):
        ids = np.column_stack((ring[:16], ring[:15:-1])).ravel()
        seen.update(tuple(sorted(row)) for row in ids.reshape(-1, 2))
        m, _ = trial.pair.allocate(z[:, ids])
        val = np.einsum("khp,hpr,p->khr", m, gain[ids], a.W)
        pieces.append(val[:, np.argsort(ids)])
        values.append(
            (ids.reshape(-1, 2), val.mean(-1).reshape(len(z), 16, 2).mean(-1))
        )
        ring[1:] = np.roll(ring[1:], 1)
    assert len(seen) == 496
    np.testing.assert_allclose(full, np.mean(pieces, axis=0), atol=1e-15, rtol=0)
    np.testing.assert_allclose((prob @ a.W).mean(1), 0.5, atol=1e-15, rtol=0)
    edges = np.concatenate([p for p, _ in values])
    reward = np.concatenate([v for _, v in values], axis=1)
    for i in range(32):
        drop = (edges != i).all(-1)
        assert drop.sum() == 465
        direct = 32 * reward.mean(-1) - 31 * reward[:, drop].mean(-1)
        np.testing.assert_allclose(jack[:, i], direct, atol=1e-14, rtol=0)
    for tag, v in doc["tests"]["contrasts"].items():
        env, s, k, h = tag.split("/")
        row = doc["five"]["rows"][f"{env}/{s}/all"]["mean"]
        assert abs(row[k] - row[h] - v["mean"]) < 1e-15
    print(
        "31 perfect matchings, 32 delete-one comparisons, 48 baselines and 36 contrasts"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
