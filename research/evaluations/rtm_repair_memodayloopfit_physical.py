"""Rebuild the frozen shifts and direct predictions using FP64 arrays."""

import numpy as np
import rtm_repair_memodaycausewrite_data as old
import rtm_repair_memodayloopfit_data as m
import rtm_repair_memodaymixgain_fit as mix
from rtm_repair_memodaycausewrite_legacy import _probability
from rtm_repair_memodaycausewrite_pack import unpack
from rtm_repair_memodayloopfit_audit import refine
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaywriter_audit import _reader

eq = np.testing.assert_array_equal


def check_train(fit):
    labels = unpack(old.read(9619))["labels"]
    y = 2.0 * labels.transpose(2, 0, 1) - 1.0
    target = 0.83 * y[::-1] + 0.17 * y
    if (
        fit["loss"].shape != (3, 33, 2, 2)
        or fit["grad"].shape != (3, 32)
        or fit["ns"].shape != (3, 3)
        or (fit["ns"] <= 0).any()
        or (fit["grad"] <= 0).any()
    ):
        raise ValueError("Invalid optimizer diagnostics")
    first = np.square(fit["basePred"] - target).mean((1, 2, 3))
    last = np.square(fit["fitPred"] - target).mean((2, 3, 4))
    eq(fit["loss"][:, 0, :, 1], 0)
    err = np.array(
        [
            abs(first[:, None] - fit["loss"][:, 0, :, 0]).max(),
            abs(last - fit["loss"][:, -1, :, 0]).max(),
        ]
    )
    np.testing.assert_allclose(err, 0.0, atol=1e-5, rtol=0)
    return err


def physical(raw, panel, i):
    params = old.read(9620 + i)
    fit = m.read(9740 + i)
    base = old.previous
    head = heads(base.pair.read(9486), i)
    x, z = (raw[k].astype(float) for k in ("x", "z"))
    w = x.shape[-1]
    eq(x.shape, (2, 16, 16, (1024, 1536)[i]))
    eq(z.shape, x.shape)
    expected = _probability(
        raw["x"].reshape(2, 64, 4, -1),
        panel,
        head,
        heads(base.read(9590), i),
        mix.read(9598),
        i,
    ).reshape(16, 16)
    np.testing.assert_allclose(
        expected, raw["prob"], atol=1e-9, rtol=0, equal_nan=False
    )
    mask = expected >= 0.5
    eq(mask, raw["prob"] >= 0.5)
    language = np.arange(16) // 4 % 2
    rx, rz = [
        tuple(field[language] for field in _reader(head, key, w))
        for key in ("avgX", "avgZ")
    ]

    def project(value, r):
        loc, sd, vec, bias = r
        return ((value - loc) * (vec / sd)).sum(-1) + bias

    mx, mz = x.mean(0), z.mean(0)
    dx, dz = (x[0] - x[1]) / 2, (z[0] - z[1]) / 2
    ctx = (mx - rx[0]) / rx[1]
    diff = dx / rx[1]
    grid = raw["grid"]
    eq(grid.shape, (18, 3, 3, 16, 16))
    err = np.zeros(6)

    def compare(value, ref, slot):
        eq(value > 0, ref > 0)
        err[slot] = max(err[slot], np.abs(value - ref).max())

    compare(raw["live"], project(raw["moved"].astype(float), rz), 0)
    eq(raw["shift"][2], 0)
    for j in range(16):
        b, d = j % 3, 2 * (j // 3 % 2)
        compare(raw["live"][:, j], grid[[0, 1, 7], b, d, j], 1)
    for b in range(3):
        for arm in range(3):
            a, c, e, v, u = (params[k][b, arm].astype(float) for k in "ABCVU")
            odd = (np.tanh(diff @ a) * (1 + np.tanh(ctx @ c / 2))) @ v
            even = np.tanh(ctx @ e) @ u
            r = rz if arm == 2 else rx
            mid, delta = (mz, dz) if arm == 2 else (mx, dx)
            anchor = (mid - r[0]) / r[1]
            for d in range(3):
                signal = (d - 1) * 2 * mask[..., None]
                move = signal * (delta + r[1] * odd) + (d != 1) * r[1] * even
                first = mid + move
                if arm == 0:
                    for k, t, reader in (
                        (7, mz, rz),
                        (15, mx + signal * dx, rx),
                        (16, mz + signal * dz, rz),
                        (17, mz + move, rz),
                    ):
                        compare(grid[k, b, d], project(t, reader), 2)
                    if d == 1:
                        for k in (0, 1, 6, 8, 9, 10, 11, 14):
                            eq(grid[k, b, d], grid[7, b, d])
                        continue
                start = (first - r[0]) / r[1]
                for q, mode in enumerate(("three", "two", "one")):
                    if arm == 0 and q == 2:
                        continue
                    pred = refine(anchor, start, fit, arm, mode) if d != 1 else start
                    state = first + (pred - start) * r[1]
                    if arm == 0:
                        for j in range(b, 16, 3):
                            if 2 * (j // 3 % 2) == d:
                                shift = state[j] - x[:, j]
                                err[3] = max(
                                    err[3], np.abs(raw["shift"][q, :, j] - shift).max()
                                )
                    else:
                        key = ((2, 12, 4), (3, 13, 5))[arm - 1][q]
                        compare(grid[key, b, d], project(state, r), 3 + arm)
    np.testing.assert_allclose(err[[0, 1, 2, 4, 5]], 0, atol=1e-4, rtol=0)
    np.testing.assert_allclose(err[3], 0, atol=1e-3, rtol=0)
    diag = raw["errors"]
    eq(diag.shape, (3, 16, 3))
    eq(raw["unbound"].shape, (24, 3))
    ok = (
        np.isfinite(diag).all()
        and diag.max() <= 0.001
        and diag.min() >= 0
        and not diag[..., 1:].any()
        and not raw["unbound"][:, 0].any()
        and np.array_equal(raw["unbound"][:, 1], raw["unbound"][:, 2])
    )
    return err, check_train(fit), ok
