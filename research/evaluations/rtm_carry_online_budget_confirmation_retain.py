"""R5518. Retain both input records when reading the final-layer interaction."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_wide as wide
import torch

base, pool, source, old, hidden = (
    wide.base,
    wide.pool,
    wide.source,
    wide.old,
    wide.hidden,
)
REG = "347627f86a5c281d8497aa8caa091f00c9aa8fbe"
LOCK = "a187a2d33836c33870fdd32cc244dc050201ddab8e9ae471e0ec898c6f69f403"
DEST = source.ROOT / "rtm-autoresearch-5518-confirmation-retain.json"
VIEWS = (*hidden.KINDS, "duplicate", "raw")
NAMES = (*VIEWS, "disabled")
D = 102


def join(raw, extra):
    if raw.shape != extra.shape or raw.shape[-1] != 54:
        raise ValueError("Expected aligned 54-column inputs")
    if not torch.equal(raw[..., :6], extra[..., :6]):
        raise ValueError("Common context changed")
    return torch.cat((raw, extra[..., 6:]), -1)


def designs(z, i, t, d, values, signals):
    raw = base.rotate(z[f"table{i}"])
    feats = [[raw, *arms] for arms in signals]
    for s, j, x in wide.designs(z, i, t, d, values, feats):
        if j == 0:
            first = x
        else:
            yield s, j - 1, join(first, x)
            if j == len(hidden.KINDS):
                yield s, 4, join(first, first)
                yield s, 5, torch.nn.functional.pad(first, (0, 48))


def solve(stats, i):
    if stats.shape != (4, len(VIEWS), D, D + 1) or i not in range(4):
        raise ValueError("Invalid moments")
    fold = np.delete(stats, i, axis=0).sum(0)
    if not np.isfinite(fold).all():
        raise ValueError("Nonfinite training data")
    gram = fold[:, :, :-1] + base.PENALTY * np.eye(D)
    beta = np.linalg.solve(gram, fold[:, :, -1:])
    np.testing.assert_allclose(gram @ beta, fold[:, :, -1:], rtol=0, atol=1e-11)
    # Raw-only padded coordinates have no effect on the regularized solve.
    assert not beta[5, 54:].any()
    return beta[..., 0]


def predictions(it, seed, q, beta):
    for n, coef in enumerate(beta):
        s, j, x = next(it)
        if (s, j) != (seed, n):
            raise ValueError("Mismatched readouts")
        yield np.clip(q + (x @ coef).numpy(), 0, 1)
    # x is the last, raw-only design. Keep the primary coefficients frozen.
    assert n == 5 and not x[..., 54:].any()
    yield np.clip(q + (x @ beta[0]).numpy(), 0, 1)


def fit(root, locks, ws):
    assert source.sha(source.DEST) == hidden.LOCKS[0][0]
    _, _, _, labs, load = base.src.side.dataset(root)
    stats = np.zeros((4, len(VIEWS), D, D + 1))
    with np.load(source.DEST) as z:
        for i in range(4):
            signals = wide.panel(i, z, locks, ws)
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
            self.signals = wide.panel(4 * self.new + i, self.z, self.locks, self.ws)
        beta = torch.from_numpy(self.beta.mean(0) if self.new else self.beta[i])
        it = designs(self.z, i, t, d, values, self.signals)
        for seed, (q, w, c, _) in enumerate(old.proposals(heads, streams)):
            self.seen[i, t] += 1
            for j, r in enumerate(predictions(it, seed, q, beta)):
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
                float(np.abs(x[..., 5, :] - target[..., 6, :]).max()),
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
            "hiddenMinusDisabled": float(means[0, 0] - means[-1, 0]),
            "hiddenMinusRaw": float(means[0, 0] - means[5, 0]),
            "pass": bool(
                means[0, 0] > max(means[1:, 0].max(), 39.24562571581676e-6)
                and not harm[0, 0]
            ),
        }


@torch.no_grad()
def report(root):
    assert source.sha(wide.DEST) == LOCK
    ref = json.loads(wide.DEST.read_text())
    assert (
        tuple(ref["names"][:7]) == base.NAMES
        and tuple(ref["policies"]) == wide.width.POLICIES
    )
    files = [source.sha(hidden.path(j)) for j in range(8)]
    assert files == ref["files"]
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
        "run": 5518,
        "registration": REG,
        "source": LOCK,
        "files": files,
        "names": NAMES,
        "policies": wide.width.POLICIES,
        "views": VIEWS,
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
