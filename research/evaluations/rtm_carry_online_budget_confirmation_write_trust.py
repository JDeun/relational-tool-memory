"""R5588. Learn decisions at the first write and at an observed later refresh."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_temporal_timing as timing
import torch

from research.runtime import rtm_write_trust as policy

s = timing.s
m, g, r = s.m, s.g, s.r
REG = "f720085254519481dd2f0fa740e3e0c8372a6320"
LOCK = "9c62a0382ecc5c800c15d12f15721e1639b1870eb06e7e05f148ee09007000ac"
DEST = s.source.ROOT / "rtm-autoresearch-5588-confirmation-write-trust.json"
HEADS = ("clipped", "brier")
ARMS = (*policy.VIEWS, "off", "noRefresh")
NAMES = (*(f"{h}.{n}" for h in HEADS for n in ARMS), "hindsight", "anchor", "first")
D = policy.WIDTH


def solve(stats):
    gram = stats[..., :D] + r.base.PENALTY * np.eye(D)
    target = stats[..., D:]
    beta = np.linalg.solve(gram, target)
    np.testing.assert_allclose(gram @ beta, target, atol=1e-10, rtol=0)
    assert not beta[:, -1, 7:].any()
    return beta.swapaxes(-1, -2).swapaxes(1, 2)


def moments(a, p, y, w, ids):
    def collect(z):
        return np.stack([np.bincount(ids, line) for line in z])

    mass = w.sum(0) / 4
    delta = p - a
    return collect(mass * delta**2), collect(mass * delta * (y - a))


def add(stats, x, aa, bb):
    flat = x.reshape(-1, D)
    stats[:, :D] += (flat.T * aa.ravel()) @ flat
    rhs = np.stack((np.clip(bb, 0, aa), bb), axis=-1)
    stats[:, D:] += flat.T @ rhs.reshape(-1, 2)


def prefix_layout(ids, rows, current):
    groups, first, inverse = np.unique(
        ids[rows], return_index=True, return_inverse=True
    )
    np.testing.assert_array_equal(groups, np.arange(len(groups)))
    inverse = inverse.reshape(-1)
    np.testing.assert_array_equal(inverse[current], ids)
    return first, inverse


def check_prefix(x, first, inverse):
    err = float(abs(x - x[:, first][:, inverse]).max())
    if err >= 1e-7:
        raise ValueError(f"Future-dependent input {err}")
    return err


class Study(g.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.stats = np.zeros((4, len(policy.VIEWS), D, D + 2))
        self.info = np.zeros((4, 256, 2, 1 + 2 * (len(NAMES) - 3)))
        self.errors = np.zeros(len(policy.VIEWS) + 1)

    def __call__(self, i, t, d, lab, streams, heads, values):
        train = self.beta is None
        h, b, k = d["index"]
        p = d["first"]
        p0, u, short, v = values[:, :, t][:, :, h, b, k].reshape(4, -1)
        np.testing.assert_allclose(p0, p, atol=1e-10, rtol=0)
        steps = self.z[f"steps{i}"]
        load = r.pool.fixed.transfer.read if self.new else s.source.read
        with load(f"{5233 + i}-replication-inputs") as f:
            np.testing.assert_array_equal(steps, f["steps"])
            flips = f["flips"]
        rows, current, first, refresh = policy.event_rows(
            h, b, k, steps[h, 5] + 2, steps[h, 6]
        )
        masks, keys = timing.partitions(steps, flips, h, b, k)
        np.testing.assert_array_equal(masks[1], refresh)
        ids = keys[1]
        reps, inverse = prefix_layout(ids, rows, current)
        if t == 0:
            self.raw = m.panel(i + 4 * self.new, self.z, self.locks, self.ws)
        idx, orig, (_, raw), arms = self.raw
        _, ix, _, distance, active = r.base.prev.current(
            self.z[f"index{i}"], self.z[f"gate{i}"], steps, t, d
        )
        np.testing.assert_array_equal(active, refresh)
        mem = idx[active[rows], t, h[rows], b[rows]]
        np.testing.assert_array_equal(orig[mem], ix[rows])
        ctx = r.base.PairedRevision.common(
            *map(torch.from_numpy, (p, d["lag"], d["log"], active, distance))
        ).expand(3, -1, -1)
        base = (
            g.readout(*r.base.rotate(self.z[f"table{i}"]), ix, ctx)
            * torch.from_numpy(short - p)[:, None]
        )
        y = lab["y"][h, k].astype(float)
        sel = None if train else r.base.src.side.groups(d, lab)
        for seed, j, x, q, w in streams:
            if j != 1:
                continue
            signals = [view[1][:, mem].numpy() for view in arms[seed][:4]]
            record = raw[:, mem].numpy()
            for fold in m.folds(i, train):
                self.seen[i, t, fold] += 1
                bd, br = (
                    z.mean(0) if self.new else z[fold] for z in (self.bd, self.br)
                )
                a = g.anchor(q, u, v, x[..., -12:], base, bd, br)
                views = list(
                    policy.features(
                        p[rows], a[:, rows], d["lag"][rows], signals, record
                    )
                )
                for j0, view in enumerate(views):
                    self.errors[j0] = max(
                        self.errors[j0], check_prefix(view, reps, inverse)
                    )
                self.observe(
                    i,
                    t,
                    fold,
                    views,
                    a,
                    p,
                    y,
                    w,
                    h,
                    ids,
                    reps,
                    inverse,
                    current,
                    first,
                    refresh,
                    u,
                    v,
                    sel,
                )
        print("fit" if train else "eval", i, t, flush=True)

    def observe(
        self,
        i,
        t,
        fold,
        views,
        a,
        p,
        y,
        w,
        h,
        ids,
        reps,
        inverse,
        current,
        first,
        refresh,
        u,
        v,
        sel,
    ):
        if self.beta is None:
            aa, bb = moments(a, p, y, w, ids)
            for n, view in enumerate(views):
                add(self.stats[fold, n], view[:, reps], aa, bb)
            return
        beta = self.beta.mean(0) if self.new else self.beta[fold]
        z = policy.rates(views, beta)
        err = float(abs(z - z[..., reps][..., inverse]).max())
        assert err < 1e-7
        self.errors[-1] = max(self.errors[-1], err)
        # Causal execution uses each path's own arrival, not any other path or group.
        rates = np.concatenate(
            (z[..., current], z[:, :1, ...][..., first]), axis=1
        ).reshape(-1, *a.shape)
        pred = a + rates * (p - a)
        ceiling = timing.grouped(a, p, y, w.sum(0), ids)
        full = np.concatenate(
            (pred, np.stack([ceiling, a, np.broadcast_to(p, a.shape)]))
        )
        self.score(i, t, full, rates, h, refresh, p, y, u, v, w, sel)
        gains = (pred - a) * (2 * y - a - pred)
        measures = np.concatenate([np.ones_like(rates[:1]), rates, gains])
        inc = np.einsum("urn,lrn->nl", w, measures) / (4 * 64)
        np.add.at(self.info[i], (h, refresh.astype(int)), inc)

    def score(self, i, t, full, rates, h, refresh, p, y, u, v, w, sel):
        self.measure(i, t, full, p, y, u, v, w, sel)

    def finish(self, labs, ref):
        v = super().finish(labs, ref)
        del v["counts"]
        n = len(NAMES) - 3
        total = self.info.mean((0, 1))
        assert (total[:, 0] > 0).all()
        np.testing.assert_allclose(
            total[:, 1 + n :].sum(0),
            np.array(v["means"])[:-3] - v["means"][-2],
            atol=1e-12,
            rtol=0,
        )
        v["histories"] = self.info.tolist()
        v["mass"] = total[:, 0].tolist()
        v["conditional"] = (total[:, 1:] / total[:, :1]).tolist()
        v["rates"] = (total[:, 1 : n + 1].sum(0) / total[:, 0].sum()).tolist()
        v["prefixErrors"] = self.errors.tolist()
        return v


@torch.no_grad()
def report(root):
    assert (
        s.source.sha(timing.DEST) == LOCK
        and s.source.sha(timing.prev.DEST) == timing.LOCK
    )
    old = json.loads(timing.DEST.read_text())
    assert old["names"][6] == "twoWrites"
    result, beta, parent = g.evaluate(root, Study, fit=solve)
    for name, v in result.items():
        prior = old[name]
        for key in ("blocks", "guards"):
            err = float(
                abs(
                    np.array(v[key])[..., -3:] - np.array(prior[key])[..., [6, -2, -1]]
                ).max()
            )
            assert err < 1e-12
            v["errors"][key + "R5587"] = err
        y = v["means"]
        assert max(y[:-3]) <= y[-3] + 1e-12
        np.testing.assert_allclose(
            sum(v["mass"]), prior["mass"][-1], atol=1e-12, rtol=0
        )
        v["required"] = max(prior["required"], max(y[1:-3]), max(y[-2:]))
        v["pass"] = bool(y[0] > v["required"] and v["harm"][0] == 0)
    return {
        "run": 5588,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "heads": HEADS,
        "views": policy.VIEWS,
        "windows": parent["windows"],
        "diagnosticOnly": ["hindsight"],
        "beta": beta.tolist(),
        "penalty": r.base.PENALTY,
        "axes": {
            "beta": "excludedPanel head view coordinate",
            "histories": "panel history refreshed [mass rates gains vs anchor]",
            "conditional": "refreshed [rates gains vs anchor] for first 18 arms",
            "prefixErrors": "by view, then rate",
        },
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
