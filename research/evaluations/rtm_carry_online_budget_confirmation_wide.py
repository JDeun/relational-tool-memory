"""R5517. Refit only the prior term on matched-width hidden and direct readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_hidden as hidden
import rtm_carry_online_budget_confirmation_width as width
import torch

base, pool, source, old = width.base, width.pool, width.source, width.old
REG = hidden.REG
LOCK = "ed4e6a42b1ef17af2846e25e060894456de692558553314723f2a05c656a51c0"
DEST = source.ROOT / "rtm-autoresearch-5517-confirmation-wide.json"
NAMES = (*base.NAMES, *hidden.KINDS)
D = 54


def solve(stats, i):
    if stats.shape != (4, len(hidden.KINDS), D, D + 1) or i not in range(4):
        raise ValueError("Expected four training panels")
    fold = np.delete(stats, i, axis=0).sum(0)
    if not np.isfinite(fold).all():
        raise ValueError("Nonfinite training data")
    gram = fold[:, :, :-1] + base.PENALTY * np.eye(D)
    beta = np.linalg.solve(gram, fold[:, :, -1:])
    np.testing.assert_allclose(gram @ beta, fold[:, :, -1:], rtol=0, atol=1e-11)
    return beta[..., 0]


def panel(j, z, locks, ws):
    i = j % 4
    raw = base.rotate(z[f"table{i}"])
    flat = raw.reshape(-1, 2, 8)
    with np.load(hidden.path(j)) as doc:
        assert int(doc["run"]) == 5509 + j and str(doc["registration"]) == REG
        assert tuple(doc["source"]) == hidden.LOCKS[j // 4] and tuple(
            doc["weights"]
        ) == tuple(locks)
        assert (
            str(doc["revision"]) == hidden.REVISION and int(doc["seed"]) == hidden.SEED
        )
        assert tuple(doc["kinds"]) == hidden.KINDS and tuple(doc["ordinary"]) == (6, 0)
        assert doc["errors"][:, :3].max() < 1e-8 and doc["errors"][:, 3:].max() < 1e-10
        scale = doc["scale"]
        np.testing.assert_allclose(
            scale * doc["rms"][1:], doc["rms"][0], rtol=1e-14, atol=0
        )
        mass, proj = map(torch.from_numpy, (doc["mass"], doc["projected"]))
        wide = torch.from_numpy(doc["reads"])
    assert wide.shape == (2, 3, 5, raw.shape[2], 16)
    signals = []
    for s, w in enumerate(ws):
        writes = hidden.pred.model.write(flat, w)
        direct = hidden.controls(writes, mass, proj)
        signals.append(
            [
                wide[:, :, s],
                *(
                    a.reshape_as(raw) * r
                    for a, r in zip(direct, scale[1:], strict=True)
                ),
            ]
        )
    return signals


def designs(z, i, t, d, values, signals):
    h, b, k = d["index"]
    _, ix, _, distance, active = base.prev.current(
        z[f"index{i}"], z[f"gate{i}"], z[f"steps{i}"], t, d
    )
    p = d["first"]
    a, u, b, v = values[:, :, t][:, :, h, b, k].reshape(4, -1)
    np.testing.assert_allclose(p, a, rtol=0, atol=1e-10)
    common = base.PairedRevision.common(
        *map(torch.from_numpy, (p, d["lag"], d["log"], active, distance))
    ).expand(3, -1, -1)
    diff = base.PairedRevision.innovations(*map(torch.from_numpy, (p, u, b, v))).expand(
        3, -1, -1
    )
    for s, arms in enumerate(signals):
        for j, (before, after) in enumerate(arms):
            features = base.PairedRevision.design(
                common, diff, before[:, ix], after[:, ix]
            )
            # R5497's prior-only coefficient is identically zero in columns 0:108.
            yield s, j, features[..., -D:].contiguous()


def fit(root, locks, ws):
    assert source.sha(source.DEST) == hidden.LOCKS[0][0]
    _, _, _, labs, load = base.src.side.dataset(root)
    stats = np.zeros((4, len(hidden.KINDS), D, D + 1))
    with np.load(source.DEST) as z:
        for i in range(4):
            signals = panel(i, z, locks, ws)
            with source.read(f"{5251 + i}-variance-duration") as r:
                values = r["values"]
            for t in range(2):
                d = load(i, t)
                h, _, k = d["index"]
                y = labs[i]["y"][h, k].astype(float)
                for s, j, x in designs(z, i, t, d, values, signals):
                    w = d["mass"][s].transpose(0, 2, 1) * (d["weight"] / 5)
                    base.add(stats[i, j], x, d["pred"][0, s, :, 2], w, y)
            print("fit", i, flush=True)
    return np.stack([solve(stats, i) for i in range(4)])


class Study:
    def __init__(self, new, z, locks, ws, beta):
        self.new, self.z, self.locks, self.ws, self.beta = new, z, locks, ws, beta
        self.seen = np.zeros((4, 2), int)
        self.out = np.zeros((4, 2, 2, 20, len(NAMES), 3))

    def __call__(self, i, t, d, lab, streams, heads, values):
        h, b, k = d["index"]
        p = d["first"]
        u, v = values[:, 1, t][:, h, b, k]
        y = lab["y"][h, k].astype(float)
        sel = base.src.side.groups(d, lab)
        if t == 0:
            self.signals = panel(4 * self.new + i, self.z, self.locks, self.ws)
        beta = torch.from_numpy(self.beta.mean(0) if self.new else self.beta[i])
        it = designs(self.z, i, t, d, values, self.signals)
        for seed, (q, w, c, group) in enumerate(old.proposals(heads, streams)):
            self.seen[i, t] += 1
            for n, coef in enumerate(beta):
                s, j, x = next(it)
                assert (s, j) == (seed, n)
                group.append(np.clip(q + (x @ coef).numpy(), 0, 1))
            for j, r in enumerate(group):
                x = old.old.minimax_revision(q, r, u, v)
                pred = old.choices(c, x, u, v)[..., :3]
                gain = (pred - p[:, None]) * (2 * y[:, None] - p[:, None] - pred)
                self.out[i, t, :, :, j] += sel @ np.einsum("urn,rnl->unl", w, gain)
        assert next(it, None) is None

    def finish(self, labs, ref):
        assert (self.seen == 5).all()
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
        n = len(NAMES)
        blocks = self.out[..., :8, :, :].reshape(4, 2, 2, 2, 4, n, 3).transpose(
            0, 3, 1, 2, 4, 5, 6
        ) / (32 * 64)
        guards = (
            self.out[..., 8:, :, :]
            .sum(0)
            .reshape(2, 2, 2, 6, n, 3)
            .transpose(2, 0, 1, 3, 4, 5)
            / den[:, None, None, :, None, None]
        )
        env = blocks.mean((0, 2, 3, 4))
        means = env.mean(0)
        np.testing.assert_allclose(
            env, guards[:, :, :, 0].mean((1, 2)), atol=1e-12, rtol=0
        )
        harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
        errors = {}
        for name, x in (("blocks", blocks), ("guards", guards)):
            target = np.asarray(ref[name])
            errors[name] = [
                float(np.abs(x[..., :7, :] - target[..., :7, :]).max()),
                float(np.abs(x[..., 1] - target[..., 0:1, 1]).max()),
            ]
            assert max(errors[name]) < 1e-12
        return {
            "means": means.tolist(),
            "harm": harm.tolist(),
            "byEnvironment": env.tolist(),
            "blocks": blocks.tolist(),
            "guards": guards.tolist(),
            "errors": errors,
            "hiddenMinusInternal": float(means[7, 0] - means[0, 0]),
            "hiddenMinusRaw": float(means[7, 0] - means[6, 0]),
            "pass": bool(
                means[7, 0] > max(np.delete(means[:, 0], 7).max(), 39.24562571581676e-6)
                and not harm[7, 0]
            ),
        }


@torch.no_grad()
def report(root):
    assert source.sha(width.DEST) == LOCK
    ref = json.loads(width.DEST.read_text())
    assert (
        tuple(ref["names"][:7]) == base.NAMES
        and tuple(ref["policies"]) == width.POLICIES
    )
    files = [source.sha(hidden.path(j)) for j in range(8)]
    locks, ws = hidden.weights()
    beta = fit(root, locks, ws)
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        path = source.ROOT / pool.fixed.transfer.INPUT if new else source.DEST
        assert source.sha(path) == hidden.LOCKS[new][0]
        with np.load(path) as z:
            test = Study(new, z, locks, ws, beta)
            labs, _ = pool.replay(new, root, source.ROOT, test)
            results[name] = test.finish(labs, ref[name])
    assert [source.sha(hidden.path(j)) for j in range(8)] == files
    return {
        "run": 5517,
        "registration": REG,
        "source": LOCK,
        "files": files,
        "names": NAMES,
        "policies": width.POLICIES,
        "views": hidden.KINDS,
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "penalty": base.PENALTY,
        "axes": ref["axes"] | {"beta": "excludedPanel view priorFeature"},
        "windows": ref["windows"],
        "pass": all(r["pass"] for r in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    pool.prev.cache.write(DEST, result)
    print(result["pass"])
