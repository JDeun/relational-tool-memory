"""R5552. Cross-fit a three-way trust gate on revised Qwen and matched direct reads."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_onset_hidden as memory
import rtm_carry_online_budget_confirmation_penalized as prior
import torch

from research.runtime.rtm_first_fallback import cues
from research.runtime.rtm_onset_trust import OnsetTrust, training_design

mix = memory.mix
score = mix.score
g, r = score.g, score.r
source = memory.source
REG = memory.REG
LOCK = "e13c6fa1422a1c5bed15cf4e62cae4a661eaa35fab5e787905f2aa3dcfea2916"
DEST = source.ROOT / "rtm-autoresearch-5552-confirmation-onset-trust.json"
VIEWS = (*r.VIEWS, "oldHidden")
NAMES = (*VIEWS, "disabled", "restored", "mixture", "anchor", "first")
WIDTH = 107
D = WIDTH * 2


def panel(j, z, locks, ws):
    table, (idx, orig, new) = memory.load(j)
    raw = memory.rotate(new)
    old = r.wide.panel(j, z, locks, ws)
    before = r.base.rotate(table)[0, :, orig]
    assert before.shape == (3, len(orig), 16)
    with np.load(memory.path(j)) as f, np.load(r.hidden.path(j)) as ref:
        assert int(f["run"]) == 5544 + j and str(f["registration"]) == REG
        assert str(f["revision"]) == memory.hidden.REVISION
        assert tuple(f["weights"]) == tuple(locks) and tuple(f["ordinary"]) == (6, 0)
        assert tuple(f["source"]) == (
            source.sha(mix.path(j)),
            source.sha(r.hidden.path(j)),
        )
        assert f["errors"].max() < 1e-8 and f["errors"][:, 2:4].max() < 1e-10
        for key, x in (("index", idx), ("prior", orig), ("records", new)):
            np.testing.assert_array_equal(f[key], x)
        scale = ref["scale"]
        proj, mass = map(torch.from_numpy, (ref["projected"], ref["mass"]))
        reads = torch.from_numpy(f["reads"])
    current = raw.flatten(-2)
    arms = []
    for s, w in enumerate(ws):
        writes = memory.pred.model.write(raw.reshape(-1, 2, 8), w)
        direct = memory.hidden.controls(writes, mass, proj)
        after = [
            reads[:, s],
            *(
                a.reshape_as(current) * b
                for a, b in zip(direct, scale[1:], strict=True)
            ),
        ]
        pairs = [
            (prev[0][:, orig], now) for prev, now in zip(old[s], after, strict=True)
        ]
        pairs.append((pairs[0][0], old[s][0][1][:, orig]))
        arms.append(pairs)
    return idx, orig, (before, current), arms


def variants(raw, extra, ctx):
    base = torch.cat((raw, ctx), -1)
    if base.shape[-1] != WIDTH - 48 or len(extra) != 5:
        raise ValueError("Unaligned inputs")
    for x in (*extra[:4], raw, None, extra[4]):
        if x is not None and not torch.equal(x[..., :6], raw[..., :6]):
            raise ValueError("Context mismatch")
        yield (
            torch.nn.functional.pad(base, (0, 48))
            if x is None
            else torch.cat((base, x[..., 6:]), -1)
        )


def folds(i, train):
    if i not in range(4):
        raise ValueError("Invalid panel")
    return [f for f in range(4) if (f != i) == train]


def solve(stats):
    if stats.shape != (4, len(VIEWS), D, D + 1) or not np.isfinite(stats).all():
        raise ValueError("Invalid training moments")
    gram = stats[..., :-1] + r.base.PENALTY * np.eye(D)
    q = stats[..., -1:]
    coef = np.linalg.solve(gram, q)
    np.testing.assert_allclose(gram @ coef, q, atol=1e-10, rtol=0)
    beta = coef[..., 0].reshape(4, len(VIEWS), 2, WIDTH)
    assert not beta[:, 5, :, WIDTH - 48 :].any()
    return beta


def predictions(designs, beta, a, p, m):
    out = []
    for j, x in enumerate(designs):
        y, weights = OnsetTrust(beta[j])(x, a, p, m)
        out.append(y.numpy())
        if j == 0:
            rates = weights.numpy()
        if j == 5:
            assert not x[..., WIDTH - 48 :].any()
            off = OnsetTrust(beta[0])(x, a, p, m)[0].numpy()
    assert j == 6
    restored = OnsetTrust(beta[0])(x, a, p, m)[0].numpy()
    preds = np.stack(
        np.broadcast_arrays(*out, off, restored, m.numpy(), a.numpy(), p.numpy())
    )
    return preds, rates


class Study(g.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.stats = np.zeros((4, len(VIEWS), D, D + 1))
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.rates = np.zeros((*self.out.shape[:-1], 4))

    def __call__(self, i, t, d, lab, streams, heads, values):
        train = self.beta is None
        h, b, k = d["index"]
        p = d["first"]
        a0, u, short, v = values[:, :, t][:, :, h, b, k].reshape(4, -1)
        np.testing.assert_allclose(p, a0, atol=1e-10, rtol=0)
        y = lab["y"][h, k].astype(float)
        if not train:
            sel = r.base.src.side.groups(d, lab)
        if t == 0:
            j = 4 * self.new + i
            self.raw = self.read_panel(j, self.z, self.locks, self.ws)
            self.flat, self.log, self.duration = score.read(j)
        idx, orig, pair, arms = self.raw
        flat = self.flat[0, 1, t, h, b, k]
        log = self.log[0, 1, t, h, b, k]
        m = self.endpoint(t, h, b, k, u, v)
        gate, steps = self.z[f"gate{i}"], self.z[f"steps{i}"]
        _, ix, _, distance, active = r.base.prev.current(idx, gate, steps, t, d)
        _, old, _, _, _ = r.base.prev.current(self.z[f"index{i}"], gate, steps, t, d)
        np.testing.assert_array_equal(orig[ix], old)
        common = r.base.PairedRevision.common(
            *map(torch.from_numpy, (p, d["lag"], d["log"], active, distance))
        ).expand(3, -1, -1)
        raw = g.readout(*pair, ix, common)
        retained = g.readout(*r.base.rotate(self.z[f"table{i}"]), old, common)
        self.validate_raw(raw, retained)
        base = retained * torch.from_numpy(short - p)[:, None]
        pt, mt, ut, ft, lt = map(torch.from_numpy, (p, m, u, flat, log))
        for s, j, x, q, w in streams:
            if j != 1:
                continue
            extras = [g.readout(*arm, ix, common) for arm in arms[s]]
            for fold in folds(i, train):
                self.seen[i, t, fold] += 1
                bd, br = (
                    z.mean(0) if self.new else z[fold] for z in (self.bd, self.br)
                )
                a = g.anchor(q, u, v, x[..., -12:], base, bd, br)
                at = torch.from_numpy(a)
                ctx = torch.cat(
                    [cues(at, pt, ut, ft), (lt / 2).tanh().expand_as(at).unsqueeze(-1)],
                    -1,
                )
                choices = variants(raw, extras, ctx)
                if train:
                    for n, design in enumerate(choices):
                        r.base.add(
                            self.stats[fold, n],
                            training_design(design, at, pt, mt),
                            a,
                            w,
                            y,
                        )
                    continue
                coeff = torch.from_numpy(
                    self.beta.mean(0) if self.new else self.beta[i]
                )
                pred, rates = self.forecast(choices, coeff, at, pt, mt)
                self.measure(i, t, pred, p, y, u, v, w, sel)
                self.record(i, t, d, active, pred, rates, y, w, sel)
                detail = np.concatenate([np.ones_like(rates[..., :1]), rates], axis=-1)
                self.rates[i, t] += sel @ np.einsum("urn,rnd->und", w, detail)
        print("fit" if train else "eval", i, t, flush=True)

    read_panel = staticmethod(panel)

    @staticmethod
    def validate_raw(raw, retained):
        np.testing.assert_array_equal(raw[..., :22], retained[..., :22])

    forecast = staticmethod(predictions)

    def endpoint(self, t, h, b, k, u, v):
        return score.span.blend(
            u, self.flat[0, 1, t, h, b, k], self.log[0, 1, t, h, b, k]
        )

    def record(self, i, t, d, active, pred, rates, y, w, sel):
        """Optional diagnostics after the forecast and main score are fixed."""

    def finish(self, labs, ref):
        result = super().finish(labs, ref)
        del result["counts"]
        total = self.rates[..., :8, :].sum((0, 1, 2, 3))
        result["rateMass"] = float(total[0])
        result["rates"] = (total[1:] / total[0]).tolist()
        np.testing.assert_allclose(sum(result["rates"]), 1, rtol=0, atol=1e-12)
        raw = (
            self.rates[..., 8:, :]
            .sum(0)
            .reshape(2, 2, 2, 6, 4)
            .transpose(2, 0, 1, 3, 4)
        )
        assert (raw[..., 0] > 0).all()
        result["guardRates"] = (raw[..., 1:] / raw[..., :1]).tolist()
        return result


def audit(test, ref, old, penalty, *, index=0):
    for key in ("blocks", "guards"):
        target = np.asarray(ref[key])[..., [index, -2, -1]]
        actual = np.asarray(test[key])[..., -3:]
        err = float(abs(target - actual).max())
        assert err < 1e-12
        test["errors"][key + "Historical"] = err
    controls = [max(ref["means"]), old["means"][0], penalty["means"][0]]
    test["externalMax"] = max(controls)
    test["pass"] = bool(test["pass"] and test["means"][0] > max(controls))


def hashes():
    return {
        fn(0).name.split("-confirmation-")[-1]: [source.sha(fn(j)) for j in range(8)]
        for fn in (memory.path, mix.path, mix.on.path)
    }


@torch.no_grad()
def report(root):
    assert source.sha(prior.DEST) == LOCK and source.sha(score.span.DEST) == score.LOCK
    penalty = json.loads(prior.DEST.read_text())
    old = json.loads(score.span.DEST.read_text())
    files = hashes()
    digest = source.sha(score.DEST)
    direct = json.loads(score.DEST.read_text())
    assert (
        direct["registration"] == mix.on.REG and direct["files"] == files["onset.npz"]
    )
    assert tuple(direct["names"]) == score.NAMES and direct["source"] == score.LOCK
    results, beta, ref = g.evaluate(root, Study, fit=solve)
    for name, x in results.items():
        audit(x, direct[name], old[name], penalty[name])
    assert hashes() == files and source.sha(score.DEST) == digest
    return {
        "run": 5552,
        "registration": REG,
        "source": digest,
        "files": files,
        "names": NAMES,
        "views": VIEWS,
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "penalty": r.base.PENALTY,
        "anchor": g.LOCK,
        "reference": LOCK,
        "axes": direct["axes"]
        | {
            "beta": "excludedPanel view action feature",
            "action": "first mixture",
            "rates": "anchor first mixture",
            "guardRates": "environment schedule error window rate",
        },
        "windows": ref["windows"],
        "pass": all(x["pass"] for x in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(p.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
    print(result["pass"])
