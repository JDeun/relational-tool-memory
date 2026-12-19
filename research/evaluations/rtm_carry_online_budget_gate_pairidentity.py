"""R5193. Enumerate matched donors to separate recipient identity and pair coherence."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_cellswap as prev
import torch

REG = "fd5ba9ae30b8356065e2dd113a66c3f659b6a01f"
LOCK = "6e40d46dc64a9dd4d93d34e3941571a5e03ecea1ea09237a8f86efd9dc4d93bb"
model = prev.model
basis = prev.basis
NAMES = ("original", "past", "recent", "pair", "independent")


def distributions(u, v, cut):
    # Rows index donor past, columns index donor recent. Keep exact multiplicities.
    n = len(u)

    def digit(i):
        s = u[:, None, i] * (v[None, :, i] - u[:, None, i])
        return (s > cut[i]).astype(np.int8) - (s < -cut[i]) + 1

    codes = 3 * digit(0) + digit(1)
    originals = codes.diagonal()
    offsets = 9 * np.arange(n)
    past = np.bincount((codes + offsets[None]).ravel(), minlength=9 * n).reshape(n, 9)
    recent = np.bincount((codes + offsets[:, None]).ravel(), minlength=9 * n).reshape(
        n, 9
    )
    pair = np.bincount(originals, minlength=9)
    assert np.array_equal(past.sum(0), recent.sum(0))
    return np.stack(
        [
            np.eye(9)[originals],
            past / n,
            recent / n,
            np.broadcast_to(pair / n, (n, 9)),
            np.broadcast_to(past.sum(0) / (n * n), (n, 9)),
        ]
    )


def exact(panel, base, a, mode, cuts, z, expected):
    common, ix, read = base[:3]
    rows = torch.where(common[:, 3] == 1)[0]
    x = common[rows]
    strata = (4 * x[:, 1] + 2 * (x[:, 5] < 0) + x[:, 4]).long().numpy()
    pos, keys, values, _ = prev.projection(panel, rows, z, 2)
    u, v = [
        read[a, :, basis.MODES.index(mode), idx].transpose(0, 1) for idx in ix[rows].T
    ]
    probs = np.zeros((5, len(rows), 9))
    counts = []
    for g in np.unique(strata):
        loc = np.flatnonzero(strata == g)
        counts.append([int(g), len(loc)])
        for seed in range(5):
            probs[:, loc] += (
                distributions(
                    u.numpy()[loc, seed], v.numpy()[loc, seed], cuts[2, seed].numpy()
                )
                / 5
            )
    assert abs(probs.sum(-1) - 1).max() < 1e-12
    out = torch.zeros(5, 24, dtype=z.dtype)
    out.index_add_(1, keys, (torch.from_numpy(probs)[:, pos] * values).sum(-1))
    state = prev.gate.state(panel[0])
    r, k = panel[3].T
    early = state[r] % 12 // 4 != 2
    b, c = panel[4][early, 1:], panel[5][early, 1:, 1:]
    first = read[a, :, basis.MODES.index(mode), ix[:, 0]].transpose(0, 1)
    code = prev.gate.index(first, cuts[1])
    code[common[:, 2] == 0] = 4
    w = z[state[r[early], None], code[r[early] % len(common)]]
    gains = ((b[:, None] - w @ c) * w).sum(-1).mean(1)
    out += z.new_zeros(24).index_add_(0, k[early], gains)
    err = float((out[0] - z.new_tensor(expected)).abs().max())
    assert err < 1e-12, err
    return out, counts, err


def summarize(scores, main):
    trials = scores.reshape(3, 4, len(NAMES), 24).mean(1)[:, :, main].mean(-1)
    orig, _, _, pair, ind = trials.T
    identity, coherence = orig - pair, pair - ind
    err = float((identity + coherence - (orig - ind)).abs().max())
    assert err < 1e-12
    return {
        "scores": scores.tolist(),
        "trialMeans": trials.tolist(),
        "identity": identity.tolist(),
        "coherence": coherence.tolist(),
        "sumError": err,
    }


@torch.no_grad()
def report(folder):
    path = basis.t.path("5192-gate-cellswap.json")
    fit = basis.t.path("5191-gate-cellfit.json")
    assert basis.t.sha(path) == LOCK and basis.t.sha(fit) == prev.LOCK
    audit = json.loads(path.read_text())
    doc = json.loads(fit.read_text())
    old = model.ray.source("5186-gate-maskfit")
    meta, panels, expanded = model.cross.load(folder)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    assert audit["keys"] == old["keys"] == doc["keys"]
    results = {}
    for a, arm in enumerate(model.cross.ARMS):
        results[arm] = {}
        for mode in ("internal", "direct"):
            raw = []
            errors = []
            for i, panel in enumerate(expanded):
                r = old["results"][arm]["records"]["after"][mode][i // 4]
                entry = doc["results"][arm]["records"][mode][i // 4]
                key = r["certificate"]
                assert entry["certificate"] == key and r["test"][i % 4] == i
                x = model.fit.witness.point(old["certificates"][key]["point"], 24, 9)
                z = model.mix(x, doc["training"][key]["fractions"])
                scores, groups, err = exact(
                    panel,
                    panels[i],
                    a,
                    mode,
                    x.new_tensor(r["cuts"]),
                    z,
                    entry["scores"][i % 4],
                )
                assert groups == audit["assignments"][i][1]["groups"]
                raw.append(scores)
                errors.append(err)
            results[arm][mode] = {
                **summarize(torch.stack(raw), main),
                "error": max(errors),
            }
            print(arm, mode, file=sys.stderr, flush=True)
    return {
        "run": 5193,
        "registration": REG,
        "source": LOCK,
        "keys": doc["keys"],
        "names": NAMES,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(report(parser.parse_args().folder), sort_keys=True, allow_nan=False)
    )
