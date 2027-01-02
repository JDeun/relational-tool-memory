"""R5585. Gate the protected forecast using only two successive writes of one episode."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_expected_read as prior
import rtm_carry_online_budget_confirmation_temporal_read as temporal
import torch

from research.runtime import rtm_temporal_trust as trust
from research.runtime.rtm_wide_interaction import controls

m = prior.m
g, r, source = m.g, m.r, m.source
T = temporal.Temporal
REG = T.registration
LOCK = "a58565d6ca31d4f705b24184d81604ecd3e81957396c4551b1208c7c427d6bd9"
META = source.ROOT / (T.tag + ".json")
DEST = source.ROOT / "rtm-autoresearch-5585-confirmation-temporal-trust.json"
NAMES = (*trust.VIEWS, "disabled", "reversed", "fallback", "anchor", "first")


@lru_cache(maxsize=1)
def archive():
    inputs = temporal.history.DEST
    assert source.sha(inputs) == T.source
    ref = json.loads(META.read_text())
    assert (
        ref["run"] == T.run_id
        and ref["registration"] == REG
        and ref["source"] == T.source
    )
    assert ref["ordinary"] == [6, 0] and len(ref["errors"]) == 5
    for z in ref["errors"]:
        assert (
            max(z.values()) < 1e-8 and z["maxOff"] < 1e-10 and z["restoration"] < 1e-8
        )
    assert source.sha(temporal.CAL) == temporal.CAL_LOCK
    calibration = json.loads(temporal.CAL.read_text())
    assert ref["revision"] == calibration["revision"]
    np.testing.assert_allclose(
        ref["scale"], calibration["scale"], atol=1e-12, rtol=1e-12
    )
    with np.load(inputs) as f:
        x = temporal.read.orient(f["x"])
        w = torch.from_numpy(f["w"])
        index, times, observed = f["index"], f["times"], f["observed"]
        assert list(f["weights"]) == ref["weights"]
    mass, proj = (
        torch.tensor(ref[k], dtype=torch.float64) for k in ("mass", "projected")
    )
    views = []
    for k, a in enumerate(w):
        path = source.ROOT / f"{T.tag}-{k}.npz"
        assert source.sha(path) == ref["digests"][k]
        with np.load(path) as f:
            assert str(f["registration"]) == REG and str(f["source"]) == T.source
            assert int(f["run"]) == T.run_id and int(f["seedIndex"]) == k
            assert (
                str(f["weights"]) == ref["weights"][k]
                and str(f["revision"]) == ref["revision"]
            )
            hidden, pre = torch.from_numpy(f["reads"])
        z = m.memory.pred.model.write(x.reshape(-1, 2, 8), a)
        actual, coeff, _ = controls(z, mass, proj)
        torch.testing.assert_close(actual.reshape_as(pre), pre, atol=1e-12, rtol=1e-12)
        views.append(
            tuple(
                (b * scale).tanh()
                for b, scale in zip(
                    (hidden, pre, coeff.reshape_as(pre)), ref["scale"][:3], strict=True
                )
            )
        )
    return index, times, observed, x.flatten(-2), views


def design_rows(i, t, d, steps):
    index, times, observed, x, views = archive()
    h, b, k = d["index"]
    due = steps[h, 5] + 2
    later = steps[h, 6]
    np.testing.assert_array_equal(times[i], m.mix.times(steps))
    keep = trust.eligible(due, later, k)
    np.testing.assert_array_equal(k - due, d["lag"])
    hh, bb = h[keep], b[keep]
    idx = index[i, t, hh, bb]
    if not len(idx) or (idx < 0).any():
        raise ValueError("Unobservable temporal read")
    common = trust.controls(x[:, idx])
    extras = [
        tuple(trust.normalize(trust.contrast(a[:, idx])) for a in seed) + common
        for seed in views
    ]
    age, elapsed = [torch.from_numpy((k - j)[keep]).double() for j in (due, later)]
    return keep, age, elapsed, extras, observed[i, hh, bb]


def solve(stats):
    assert stats.shape == (4, len(trust.VIEWS), trust.WIDTH, trust.WIDTH + 1)
    gram = stats[..., :-1] + r.base.PENALTY * np.eye(trust.WIDTH)
    b = np.linalg.solve(gram, stats[..., -1:])
    np.testing.assert_allclose(gram @ b, stats[..., -1:], atol=1e-10, rtol=0)
    assert not b[:, -1, 7:].any()
    return b[..., 0]


def predict(choices, beta, a, p, keep):
    xs = list(choices)
    resp = [trust.rate(x, z) for x, z in zip(xs, beta, strict=True)]
    resp.append(trust.rate(xs[-1], beta[0]))
    rev = xs[0].clone()
    rev[..., 7:] *= -1
    resp.append(trust.rate(rev, beta[0]))
    resp.append(torch.ones_like(resp[0]))
    rates = torch.stack(resp).numpy()
    out = np.broadcast_to(a, (len(NAMES), *a.shape)).copy()
    out[:-2, :, keep] = a[:, keep] + rates * (p[keep] - a[:, keep])
    out[-1] = p
    np.testing.assert_array_equal(out[0][:, ~keep], a[:, ~keep])
    np.testing.assert_allclose(
        out[-3][:, keep], np.broadcast_to(p[keep], a[:, keep].shape), rtol=0, atol=1e-12
    )
    return out, rates


class Study(g.Study):
    designs = staticmethod(trust.designs)

    def score(self, i, t, pred, rates, keep, h, p, y, u, v, w, sel):
        self.measure(i, t, pred, p, y, u, v, w, sel)

    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.stats = np.zeros((4, len(trust.VIEWS), trust.WIDTH, trust.WIDTH + 1))
        self.info = np.zeros((4, 256, 2, 1 + 2 * (len(NAMES) - 2)))

    def __call__(self, i, t, d, lab, streams, heads, values):
        train = self.beta is None
        h, b, k = d["index"]
        p = d["first"]
        p0, u, short, v = values[:, :, t][:, :, h, b, k].reshape(4, -1)
        np.testing.assert_allclose(p0, p, atol=1e-10, rtol=0)
        steps = self.z[f"steps{i}"]
        keep, age, elapsed, features, answer = design_rows(
            i + 4 * self.new, t, d, steps
        )
        _, ix, _, distance, active = r.base.prev.current(
            self.z[f"index{i}"], self.z[f"gate{i}"], steps, t, d
        )
        assert active[keep].all()
        ctx = r.base.PairedRevision.common(
            *map(torch.from_numpy, (p, d["lag"], d["log"], active, distance))
        ).expand(3, -1, -1)
        raw = g.readout(*r.base.rotate(self.z[f"table{i}"]), ix, ctx)
        base = raw * torch.from_numpy(short - p)[:, None]
        y = lab["y"][h, k].astype(float)
        if not train:
            sel = r.base.src.side.groups(d, lab)
        for seed, j, x, q, w in streams:
            if j != 1:
                continue
            for fold in m.folds(i, train):
                self.seen[i, t, fold] += 1
                bd, br = (
                    b.mean(0) if self.new else b[fold] for b in (self.bd, self.br)
                )
                a = g.anchor(q, u, v, x[..., -12:], base, bd, br)
                at, pt = map(torch.from_numpy, (a[:, keep], p[keep]))
                common = trust.context(at, pt, age, elapsed)
                xs = self.designs(common, features[seed])
                if train:
                    for n, z in enumerate(xs):
                        r.base.add(
                            self.stats[fold, n],
                            z * (pt - at)[..., None],
                            a[:, keep],
                            w[:, :, keep],
                            y[keep],
                        )
                    continue
                beta = torch.from_numpy(self.beta.mean(0) if self.new else self.beta[i])
                pred, rates = predict(xs, beta, a, p, keep)
                self.score(i, t, pred, rates, keep, h, p, y, u, v, w, sel)
                act = pred[:-2][:, :, keep]
                gain = (act - at.numpy()) * (2 * y[keep] - at.numpy() - act)
                items = np.concatenate((np.ones_like(rates[:1]), rates, gain))
                rows = np.einsum("urn,lrn->nl", w[:, :, keep], items) / (4 * 64)
                np.add.at(self.info[i], (h[keep], answer), rows)
        print("fit" if train else "eval", i, t, flush=True)

    def finish(self, labs, ref):
        result = super().finish(labs, ref)
        del result["counts"]
        total = self.info.mean((0, 1))
        n = len(NAMES) - 2
        gain = total[:, 1 + n :].sum(0)
        np.testing.assert_allclose(
            gain,
            np.asarray(result["means"])[:-2] - result["means"][-2],
            atol=1e-12,
            rtol=0,
        )
        assert (total[:, 0] > 0).all()
        result["mass"] = total[:, 0].tolist()
        result["conditional"] = (total[:, 1:] / total[:, :1]).tolist()
        result["histories"] = self.info.tolist()
        return result


@torch.no_grad()
def report(root):
    assert source.sha(prior.DEST) == LOCK
    full = prior.s.prior.s.proj.FULL
    assert source.sha(prior.s.hzn.path(5555)) == full
    old = json.loads(prior.DEST.read_text())
    ref = json.loads(prior.s.hzn.path(5555).read_text())
    digest = source.sha(META)
    result, beta, parent = g.evaluate(root, Study, fit=solve)
    for name, v in result.items():
        for k in ("blocks", "guards"):
            err = float(
                abs(np.array(v[k])[..., -2:] - np.array(ref[name][k])[..., -2:]).max()
            )
            assert err < 1e-12
            v["errors"][k + "R5555"] = err
        y = v["means"]
        peak = max(
            max(y[1:]), max(old[name]["means"]), old[name]["thresholdExcludingTarget"]
        )
        v["thresholdExcludingTarget"] = peak
        v["prediction"] = [y[0] > y[-3], y[0] > y[-2], y[0] > max(y[1:8])]
        v["pass"] = bool(v["pass"] and y[0] > peak)
    assert digest == source.sha(META)
    return {
        "run": 5585,
        "registration": REG,
        "source": digest,
        "baseline": full,
        "prior": LOCK,
        "names": NAMES,
        "windows": parent["windows"],
        "axes": old["axes"]
        | {
            "beta": "excludedPanel view feature",
            "histories": "panel history check [mass rates gains]",
            "conditional": "check [rates gains]",
            "gains": "vs anchor, names before anchor",
        },
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "penalty": r.base.PENALTY,
        "pass": all(v["pass"] for v in result.values()),
        **result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    r.pool.prev.cache.write(DEST, doc)
    print(doc["pass"])
