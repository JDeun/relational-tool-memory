"""R5520. Learn when to restore the first prediction after a protected revision."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_retain as r
import torch

from research.runtime.rtm_first_fallback import FirstFallback, cues, features

REG = "915d5a93c61b480c9393bfd364d887435699f2a2"
LOCK = "2780829ebeba049e5690e8e038f5f003fcf3b9a8d1832148fcdc5d898420721e"
DIRECT = "dc1337970e946c47831085696a1598cefc991a49a1bf9f58bc5819cb05548e49"
DEST = r.source.ROOT / "rtm-autoresearch-5520-confirmation-fallback.json"
NAMES = (*r.NAMES, "anchor", "first")
D = 106


def readout(before, after, idx, common):
    a, b = before[:, idx].tanh(), after[:, idx].tanh()
    return torch.cat((common, a, b, ((b - a) * 100).tanh()), -1)


def variants(raw, others, ctx):
    for x in others:
        yield features(raw, x, ctx)
    yield features(raw, raw, ctx)
    yield torch.nn.functional.pad(torch.cat((raw, ctx), -1), (0, 48))


def solve(stats):
    if stats.shape != (4, 6, D, D + 1) or not np.isfinite(stats).all():
        raise ValueError("Invalid cross-fit layout")
    gram = stats[..., :-1] + r.base.PENALTY * np.eye(D)
    b = stats[..., -1:]
    beta = np.linalg.solve(gram, b)
    np.testing.assert_allclose(gram @ beta, b, atol=1e-10, rtol=0)
    assert not beta[:, 5, 58:].any()
    return beta[..., 0]


def reference(q, direct, bd):
    return q + 0.1 * (np.clip(q + (direct @ bd).numpy(), 0, 1) - q)


def anchor(q, u, v, direct, base, bd, br):
    c = reference(q, direct, bd)
    proposal = np.clip(q + (base @ br).numpy(), 0, 1)
    return r.old.project_revision(
        c, r.old.old.minimax_revision(q, proposal, u, v), u, v
    )


def tally(w, rate, active, cur):
    full = (rate == 1) & active
    wait = full[:, cur - 1] & active[:, cur]
    return np.array(
        [
            w[active].sum(),
            w[full].sum(),
            w[(rate == 0) & active].sum(),
            (w * rate * active).sum(),
            w[:, cur][wait].sum(),
            w[:, cur][wait & ~full[:, cur]].sum(),
        ]
    )


class Study:
    def __init__(self, new, z, locks, ws, bd, br, beta=None):
        self.new, self.z, self.locks, self.ws = new, z, locks, ws
        self.bd, self.br, self.beta = bd, br, beta
        self.stats = np.zeros((4, 6, D, D + 1))
        self.out = np.zeros((4, 2, 2, 20, len(NAMES)))
        self.seen = np.zeros((4, 2, 4), int)
        self.counts = np.zeros((7, 6))

    def __call__(self, i, t, d, lab, streams, heads, values):
        h, b, k = d["index"]
        p = d["first"]
        p0, u, short, v = values[:, :, t][:, :, h, b, k].reshape(4, -1)
        np.testing.assert_allclose(p, p0, atol=1e-10, rtol=0)
        y = lab["y"][h, k].astype(float)
        sel = r.base.src.side.groups(d, lab)
        cur = r.base.prev.previous(d)
        if t == 0:
            self.signals = r.wide.panel(4 * self.new + i, self.z, self.locks, self.ws)
        _, ix, _, distance, active = r.base.prev.current(
            self.z[f"index{i}"], self.z[f"gate{i}"], self.z[f"steps{i}"], t, d
        )
        common = r.base.PairedRevision.common(
            *map(torch.from_numpy, (p, d["lag"], d["log"], active, distance))
        ).expand(3, -1, -1)
        raw = readout(*r.base.rotate(self.z[f"table{i}"]), ix, common)
        base = raw * torch.from_numpy(short - p)[:, None]
        first = torch.from_numpy(p)
        train = self.beta is None
        for s, j, x, q, w in streams:
            if j != 1:
                continue
            extras = [readout(*pair, ix, common) for pair in self.signals[s]]
            for fold in range(4) if train else [i]:
                if train and fold == i:
                    continue
                self.seen[i, t, fold] += 1
                bd, br = (
                    a.mean(0) if self.new else a[fold] for a in (self.bd, self.br)
                )
                a = anchor(q, u, v, x[..., -12:], base, bd, br)
                at = torch.from_numpy(a)
                ctx = cues(at, first, torch.from_numpy(u), torch.from_numpy(v))
                choices = variants(raw, extras, ctx)
                shift, context = self.action(at, first, q, x[..., -12:], bd, u, v)
                if train:
                    for n, design in enumerate(choices):
                        self.accumulate(
                            fold, n, design * shift.unsqueeze(-1), a, w, y, sel, t
                        )
                    continue
                coeff = torch.from_numpy(
                    self.beta.mean(0) if self.new else self.beta[i]
                )
                forecasts = self.predictions(coeff, choices, at, first, w, cur, context)
                self.measure(i, t, forecasts, p, y, u, v, w, sel)
        print("fit" if train else "eval", i, t, flush=True)

    def accumulate(self, fold, n, x, a, w, y, sel, t):
        r.base.add(self.stats[fold, n], x, a, w, y)

    def action(self, at, first, q, direct, bd, u, v):
        return first - at, None

    def predictions(self, coeff, choices, at, first, w, cur, context):
        a, p = at.numpy(), first.numpy()
        preds = []
        for n, design in enumerate(choices):
            pred, rate = FirstFallback(coeff[n])(at, first, design)
            preds.append(pred.numpy())
            self.counts[n] += tally(w.sum(0), rate.numpy(), a != p, cur)
        # The raw-only variant pads the last 48 coordinates with zeros.
        assert n == 5 and not design[..., 58:].any()
        pred, rate = FirstFallback(coeff[0])(at, first, design)
        self.counts[6] += tally(w.sum(0), rate.numpy(), a != p, cur)
        forecasts = np.stack([*preds, pred.numpy(), a, np.broadcast_to(p, a.shape)])
        return forecasts

    def measure(self, i, t, forecasts, p, y, u, v, w, sel):
        gain = (forecasts - p) * (2 * y - p - forecasts)
        self.out[i, t] += sel @ np.einsum("urn,lrn->unl", w, gain)

    def check(self, training):
        pattern = np.eye(4, dtype=int)[:, None, :]
        np.testing.assert_array_equal(
            self.seen,
            np.broadcast_to(
                5 * (1 - pattern if training else pattern), self.seen.shape
            ),
        )

    def finish(self, labs, ref):
        self.check(False)
        den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
        n = self.out.shape[-1]
        blocks = self.out[..., :8, :].reshape(4, 2, 2, 2, 4, n).transpose(
            0, 3, 1, 2, 4, 5
        ) / (32 * 64)
        guards = (
            self.out[..., 8:, :].sum(0).reshape(2, 2, 2, 6, n).transpose(2, 0, 1, 3, 4)
            / den[:, None, None, :, None]
        )
        env = blocks.mean((0, 2, 3, 4))
        means = env.mean(0)
        np.testing.assert_allclose(
            env, guards[:, :, :, 0].mean((1, 2)), atol=1e-12, rtol=0
        )
        harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
        errors = {}
        for name, x in (("blocks", blocks), ("guards", guards)):
            target = np.asarray(ref[name])[..., 5, 0]
            errors[name] = float(np.abs(x[..., -2] - target).max())
            assert errors[name] < 1e-12 and not x[..., -1].any()
        return {
            "means": means.tolist(),
            "harm": harm.tolist(),
            "byEnvironment": env.tolist(),
            "blocks": blocks.tolist(),
            "guards": guards.tolist(),
            "errors": errors,
            "counts": self.counts.tolist(),
            "pass": bool(
                means[0] > max(means[1:].max(), 39.24562571581676e-6) and not harm[0]
            ),
        }


@torch.no_grad()
def evaluate(root, study_type, *, fit=solve):
    assert r.source.sha(r.DEST) == LOCK and r.source.sha(r.base.DEST) == DIRECT
    ref = json.loads(r.DEST.read_text())
    prior = json.loads(r.base.DEST.read_text())
    assert tuple(ref["names"]) == r.NAMES and prior["names"][1] == "direct"
    assert ref["files"] == [r.source.sha(r.hidden.path(j)) for j in range(8)]
    locks, ws = r.hidden.weights()
    bd = np.asarray(prior["beta"][1])[:, :, 2]
    br = np.asarray(ref["beta"])[:, 5]
    assert not bd[:, :-12].any() and not br[:, 54:].any()
    args = locks, ws, torch.from_numpy(bd[:, -12:]), torch.from_numpy(br[:, :54])
    assert r.source.sha(r.source.DEST) == r.hidden.LOCKS[0][0]
    with np.load(r.source.DEST) as z:
        study = study_type(0, z, *args)
        r.pool.replay(0, root, r.source.ROOT, study)
        study.check(True)
        beta = fit(study.stats)
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        path = r.source.ROOT / r.pool.fixed.transfer.INPUT if new else r.source.DEST
        assert r.source.sha(path) == r.hidden.LOCKS[new][0]
        with np.load(path) as z:
            test = study_type(new, z, *args, beta)
            labs, _ = r.pool.replay(new, root, r.source.ROOT, test)
            results[name] = test.finish(labs, ref[name])
    return results, beta, ref


def report(root):
    results, beta, ref = evaluate(root, Study)
    return {
        "run": 5520,
        "registration": REG,
        "source": LOCK,
        "direct": DIRECT,
        "names": NAMES,
        "axes": {
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
            "beta": "excludedPanel view feature",
            "counts": "view [active full zero rateMass previousFull resume]",
        },
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "views": r.VIEWS,
        "windows": ref["windows"],
        "pass": all(e["pass"] for e in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
