"""R5508. Compare two-coordinate cause projections to matched frozen readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_protected as old
import torch

pool = old.old.pool
base, source = pool.base, pool.source
REG = "6ace75588f08c00a9fc831957c579a441b66e34d"
LOCK = "0fbcf5274bcfc37aac67ab4a957d438a36af9ecf754744390fba024bf060f8b9"
DEST = source.ROOT / "rtm-autoresearch-5508-confirmation-width.json"
SEEDS = tuple(range(550801, 550806))
VIEWS = (
    "contrast",
    "sum",
    "pair12",
    "pair13",
    "pair23",
    *(f"random{s}" for s in SEEDS),
)
NAMES = (*base.NAMES, *VIEWS, "randomMean")
POLICIES = ("both", "reference", "unrestricted")


def projection_bank():
    result = []
    for seed in SEEDS:
        raw = np.random.default_rng(seed).standard_normal((16, 2))
        q, r = np.linalg.qr(raw)
        q = q * np.sign(np.diag(r))
        np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-14, rtol=0)
        result.append(q)
    return torch.from_numpy(np.stack(result))


def project(seq, bank):
    if seq.shape[-1] != 16 or bank.shape != (5, 16, 2) or not torch.isfinite(seq).all():
        raise ValueError("Expected complete paired writes")
    p = seq[..., 4:7]
    if (p < 0).any() or (p.sum(-1) > 1 + 1e-12).any():
        raise ValueError("Invalid cause probabilities")
    a, b, c = p.unbind(-1)
    contrast = torch.stack(((a - b) / np.sqrt(2), (a + b - 2 * c) / np.sqrt(6)), -1)
    torch.testing.assert_close(
        contrast.square().sum(-1),
        (p - p.mean(-1, True)).square().sum(-1),
        atol=1e-14,
        rtol=0,
    )
    total = torch.stack((p.sum(-1), torch.zeros_like(a)), -1)
    return torch.stack(
        [
            contrast,
            total,
            p[..., [0, 1]],
            p[..., [0, 2]],
            p[..., [1, 2]],
            *(seq @ q for q in bank),
        ]
    )


def designs(z, i, t, d, values, bank):
    _, ix, _, distance, active = base.prev.current(
        z[f"index{i}"], z[f"gate{i}"], z[f"steps{i}"], t, d
    )
    h, b, k = d["index"]
    a, u, oldp, v = values[:, :, t][:, :, h, b, k].reshape(4, -1)
    np.testing.assert_allclose(a, d["first"], atol=1e-10, rtol=0)
    common = base.PairedRevision.common(
        *map(torch.from_numpy, (d["first"], d["lag"], d["log"], active, distance))
    )
    diff = base.PairedRevision.innovations(
        *map(torch.from_numpy, (d["first"], u, oldp, v))
    )
    table = z[f"table{i}"]
    raw = base.rotate(table)
    for j, order in enumerate(((0, 1, 2), (2, 0, 1), (1, 2, 0))):
        np.testing.assert_array_equal(
            raw[:, j, :, 4:7].numpy(), table[[0, 2], :, 0, 4:7][..., list(order)]
        )
    for a, b in project(raw, bank):
        yield base.PairedRevision.design(
            common.expand(3, -1, -1), diff.expand(3, -1, -1), a[:, ix], b[:, ix]
        )


def fit(root, bank):
    assert source.sha(source.DEST) == base.src.refresh.LOCK
    _, _, _, labs, load = base.src.side.dataset(root)
    stats = np.zeros((len(VIEWS), 4, 36, 37))
    with np.load(source.DEST) as z:
        for i in range(4):
            with source.read(f"{5251 + i}-variance-duration") as r:
                values = r["values"]
            for t in range(2):
                d = load(i, t)
                h, _, k = d["index"]
                y = labs[i]["y"][h, k].astype(float)
                for j, x in enumerate(designs(z, i, t, d, values, bank)):
                    for s in range(5):
                        w = d["mass"][s].transpose(0, 2, 1) * (d["weight"] / 5)
                        base.add(stats[j, i], x, d["pred"][0, s, :, 2], w, y)
            print("train", i, flush=True)
    return np.array([[base.solve(a, i) for i in range(4)] for a in stats])


def weights(beta, new, i):
    if (
        beta.shape != (len(VIEWS), 4, 36, 3)
        or not np.isfinite(beta).all()
        or i not in range(4)
    ):
        raise ValueError("Invalid coefficients")
    out = beta.mean(1) if new else beta[:, i]
    assert not out[:, :24, 2].any()
    return torch.from_numpy(out[:, :, 2].copy())


class Test:
    def __init__(self, z, bank, beta, new):
        self.z, self.bank, self.beta, self.new = z, bank, beta, new
        self.out = np.zeros((4, 2, 2, 20, len(NAMES), 3))
        self.seen = np.zeros((4, 2), int)

    def __call__(self, i, t, d, lab, streams, heads, values):
        h, b, k = d["index"]
        p = d["first"]
        u, v = values[:, 1, t][:, h, b, k]
        coef = weights(self.beta, self.new, i)
        delta = np.stack(
            [
                (x @ w).numpy()
                for x, w in zip(
                    designs(self.z, i, t, d, values, self.bank), coef, strict=True
                )
            ]
        )
        y = lab["y"][h, k].astype(float)
        sel = base.src.side.groups(d, lab)
        for q, w, c, group in old.proposals(heads, streams):
            self.seen[i, t] += 1
            for j, r in enumerate([*group, *np.clip(q + delta, 0, 1)]):
                x = old.old.minimax_revision(q, r, u, v)
                pred = old.choices(c, x, u, v)[..., :3]
                gain = (pred - p[:, None]) * (2 * y[:, None] - p[:, None] - pred)
                self.out[i, t, :, :, j] += sel @ np.einsum("urn,rnl->unl", w, gain)
        # Average losses across seeds. Do not score a mean prediction.
        self.out[i, t, :, :, -1] = self.out[i, t, :, :, -6:-1].mean(-2)

    def finish(self, labs, ref):
        assert (self.seen == 5).all()
        n = len(NAMES)
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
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
                float(np.abs(x[..., :7, :] - target[..., :3]).max()),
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
            "contrastMinusInternal": float(means[7, 0] - means[0, 0]),
            "contrastMinusRaw": float(means[7, 0] - means[6, 0]),
            "contrastFewerLosses": bool(harm[7, 0] < harm[0, 0]),
        }


@torch.no_grad()
def report(root):
    assert source.sha(old.DEST) == LOCK
    ref = json.loads(old.DEST.read_text())
    assert tuple(ref["names"]) == base.NAMES and tuple(ref["policies"][:3]) == POLICIES
    bank = projection_bank()
    beta = fit(root, bank)
    out = {}
    for new, name in enumerate(("R5264", "R5473")):
        path = source.ROOT / pool.fixed.transfer.INPUT if new else source.DEST
        with np.load(path) as z:
            test = Test(z, bank, beta, new)
            labs, _ = pool.replay(new, root, source.ROOT, test)
            out[name] = test.finish(labs, ref[name])
    return {
        "run": 5508,
        "registration": REG,
        "reference": LOCK,
        "names": NAMES,
        "policies": POLICIES,
        "views": VIEWS,
        "seeds": SEEDS,
        "bank": bank.tolist(),
        "penalty": base.PENALTY,
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(1).tolist(),
        "windows": ref["windows"],
        "axes": {
            "blocks": "panel environment schedule error family name policy",
            "guards": "environment schedule error window name policy",
            "means": "name policy",
            "beta": "view excludedPanel feature fit (all, reply, prior)",
        },
        **out,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(parser.parse_args().root)
    pool.prev.cache.write(DEST, doc)
    for k in ("R5264", "R5473"):
        print(k, doc[k]["contrastMinusInternal"], doc[k]["contrastMinusRaw"])
