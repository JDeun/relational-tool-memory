"""R2087. Track recovered cohorts before each of eight possible internal writes."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_delivery_review_data as training
import rtm_carry_online_filter as exact
import rtm_carry_online_recovery as old
import torch

SOURCE = "ea3fad226f23a4e2296309bfec9407d6431d3c9a1919ab39116188b895475fb8"
PATH = old.PATH.with_name("rtm-autoresearch-2087-recovery-inputs.npz")
sha = old.tree.sha


class Timeline:
    def __init__(self, n, slots, bits):
        self.pool = np.zeros((5, 9, n))
        self.x = np.zeros((8, 2, 8))
        self.j = 0
        self.slots = slots
        self.bits = bits
        self.mass = np.zeros((64, 8))
        self.hit = np.zeros_like(self.mass)
        self.previous = 0.0

    def observe(self, t, check, fixed, normal, positive):
        self.check = check
        if check and self.j:
            self.pool = exact.advance(self.pool)
        if np.max(np.abs(self.pool.sum(1) - fixed)) > 1e-11:
            raise ArithmeticError("cohorts lost mass")
        self.pos = (self.pool * positive[:, None]).sum((0, 2))
        self.pool *= normal[:, None]

    def record(self, t, wait, old_mass, total, hit):
        self.pool /= total
        self.mass[t] = self.pool[:, :8].sum((0, 2))
        self.hit[t] = self.pos[:8] / total
        z = self.pool.sum()
        if self.check:
            j = self.j
            active = old_mass.sum((2, 3)) / total
            channel = wait.sum(-1) / total + active.sum(1) + self.pool.sum((1, 2))
            error = channel @ exact.ERROR
            restored = self.pos.sum() / total
            p = hit / total
            a = (p - restored) / (1 - z) if 1 - z > 1e-12 else p
            b = restored / z if z > 1e-12 else p
            self.x[j, 0] = [
                1,
                2 * int(self.bits[j]) - 1,
                int(self.slots[j]) - 1,
                t / 63,
                j / 7,
                error,
                wait.sum() / total,
                p,
            ]
            self.x[j, 1] = [
                1,
                z,
                z - self.previous,
                *active.sum(0),
                b,
                b - a,
                old_mass[:, :, -4:].sum() / total,
            ]
            self.previous = z
            self.j += 1

    def recover(self, returning):
        # Cohort j first becomes eligible at the next check j (0-based).
        self.pool[:, self.j] += returning


def trace(args, slots, read, verified=None):
    tracker = Timeline(len(args[0]), slots, read)
    pred, _ = old.compact(
        args, slots, read, verified, buckets=4, assign=old.partition, trace=tracker
    )
    assert tracker.j == 8
    return tracker.x, tracker.mass, tracker.hit, pred[1]


def training_rows():
    r = training.receipts
    assert sha(r.PATH) == training.TRAIN
    archive = r.prior.b.fresh.read(r.PATH)
    assert archive["run"] == 1910 and archive["source"] == r.prior.data.timing.TRAIN
    for row, item in zip(archive["rows"], r.prior.histories(), strict=True):
        v, j, fixture, _, args, _ = item
        assert (v, j, fixture) == (row["version"], row["index"], row["fixture"])
        checks = row["checks"]
        np.testing.assert_array_equal([c["step"] for c in checks], args[3])
        slots = r.select(args)
        assert slots == [c["branch"] for c in checks]
        yield args, slots, np.array([c["bit"] for c in checks], int)


def held_rows(saved):
    for g, (args, bits) in enumerate(old.tree.prior.trial.trial.histories()):
        slots = saved["slots"][g]
        np.testing.assert_array_equal(args[3], saved["steps"][g])
        yield args, slots, bits[np.arange(8), slots].astype(int)


def pack(rows, flips):
    n = len(flips)
    x = np.zeros((n, 9, 8, 2, 8))
    mass = np.zeros((n, 9, 64, 8))
    hit = np.zeros_like(mass)
    keep = np.zeros((n, 9, 64))
    steps = np.zeros((n, 8), int)
    for i, (row, masks) in enumerate(zip(rows, flips, strict=True)):
        args, slots, bits = row
        steps[i] = args[3]
        for mask in np.unique(masks):
            read = bits ^ old.mix.MASKS[mask]
            values = trace(args, slots, read)
            for arr, y in zip((x, mass, hit, keep), values, strict=True):
                arr[i, masks == mask] = y
        if (i + 1) % 32 == 0:
            print("cohorts", n, i + 1, flush=True)
    return {
        "x": x,
        "mass": mass,
        "hit": hit,
        "keep": keep,
        "steps": steps,
        "flips": flips,
    }


def verify(doc):
    assert sha(old.PATH) == SOURCE and str(doc["source"]) == SOURCE
    assert (
        str(doc["training"]) == training.TRAIN
        and sha(training.receipts.PATH) == training.TRAIN
    )
    with np.load(old.PATH) as f:
        np.testing.assert_allclose(
            doc["test_keep"], f["forecast"][0], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(doc["test_steps"], f["steps"])
    for prefix, n, seed in (("", 128, 208701), ("test_", 384, 208501)):
        x, m, h, p, t, bits = (
            doc[prefix + k] for k in ("x", "mass", "hit", "keep", "steps", "flips")
        )
        assert x.shape == (n, 9, 8, 2, 8) and m.shape == h.shape == (n, 9, 64, 8)
        assert p.shape == (n, 9, 64) and t.shape == (n, 8)
        assert (np.diff(t) > 0).all() and 0 <= t.min() <= t.max() < 64
        np.testing.assert_array_equal(bits, old.data.sample(n, seed))
        assert np.isfinite(x).all() and np.max(abs(x)) <= 1 + 1e-9
        assert (h >= 0).all() and (m >= h - 1e-12).all()
        assert (h.sum(-1) <= p + 1e-12).all() and (
            (m - h).sum(-1) <= 1 - p + 1e-12
        ).all()
        assert np.isfinite(m).all() and np.isfinite(h).all()
        for i in range(n):
            count = np.searchsorted(t[i], np.arange(64), side="right")
            assert not np.any(m[i] * (np.arange(8) > count[:, None]))
            for j, end in enumerate([*t[i], 64]):
                start = t[i, j - 1] if j else 0
                _, ix, inv = np.unique(
                    bits[i] % (1 << j), return_index=True, return_inverse=True
                )
                for a in (m, h, p):
                    u = a[i, :, start:end]
                    np.testing.assert_array_equal(u, u[ix][inv])
                if j:
                    u = x[i, :, j - 1]
                    np.testing.assert_array_equal(u, u[ix][inv])


def prepare():
    assert sha(old.PATH) == SOURCE
    train = pack(training_rows(), old.data.sample(128, 208701))
    with np.load(old.PATH) as f:
        saved = {k: f[k] for k in ("steps", "slots", "flips")}
    held = pack(held_rows(saved), saved["flips"])
    train.update({"test_" + k: v for k, v in held.items()})
    train.update(source=np.array(SOURCE), training=np.array(training.TRAIN))
    verify(train)
    return train


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PATH)
    path = parser.parse_args().output
    doc = prepare()
    if path.exists():
        with np.load(path) as f:
            assert set(f.files) == set(doc)
            for k, v in doc.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **doc)
    print(sha(path), flush=True)
