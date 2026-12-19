"""R4125-4129. Project an adaptive reader onto a clock and direction table without labels."""

import numpy as np
import rtm_carry_online_budget_frozen_forecasts as forecast
import torch

PATH = forecast.ROOT / "rtm-autoresearch-4125-clock-table.npz"
REGISTER = "235ea5ac7662e8d5e3eb4d8046e517e86d563883"
SEEDS = (413601, 413602)


def geometry(doc, t):
    first = doc["one"][t]
    ab = doc["ab"][t]
    move = ab + 0.8 * (doc["two"][t] - ab) - first
    time = np.arange(64)
    u, v = (doc["steps"][:, j, None, None] for j in (5, 6))
    u = u + 2
    late = (v > u) & (time >= v)
    age = (time - np.where(late, v, u)).clip(0)
    cell = 128 * late + 2 * age + (move > 0)
    assert not np.where(time < u, move, 0).any()
    mass = doc["prob"][t, :, :, None] * move**2
    return first, move, cell, mass, late


def adaptive(doc, t, seed, geo):
    first, move, cell, _, late = geo
    a, b = doc["indices"][:, t]
    index = np.where(late, b[..., None], a[..., None])
    signal = doc["signals"][:, seed, :2][:, :, index, (move < 0).astype(int)]
    rate = doc["table"][cell] * (1 - abs(signal)) + np.maximum(signal, 0)
    actual = forecast.forecasts(doc, t, seed)[:, :2]
    np.testing.assert_allclose(first + rate * move, actual, rtol=0, atol=5e-16)
    assert 0 <= rate.min() <= rate.max() <= 1
    return rate, actual


def project(cell, mass, rate, fallback):
    # Accumulate the bounded coefficients directly to avoid (P-A)/D for tiny D.
    valid = mass > 0
    k = cell[valid]
    w = mass[valid]
    z = rate[:, :, valid].reshape(6, -1)
    total = np.bincount(k, w, minlength=256)
    num = np.array([np.bincount(k, w * r, minlength=256) for r in z])
    out = np.broadcast_to(fallback, num.shape).copy()
    np.divide(num, total, out=out, where=total > 0)
    assert 0 <= out.min() <= out.max() <= 1
    assert not (out[:, total == 0] - fallback[total == 0]).any()
    return out.reshape(3, 2, 256), total


def check_projection(geo, rate, actual, table):
    first, move, cell, mass, _ = geo
    use = mass > 0
    k = cell[use]
    weight = mass[use]
    pred = table[:, :, k]
    delta = rate[:, :, use] - pred
    # Check normal equations from the literal predictions, independently of bincount.
    g = np.zeros((3, 2, 256))
    r = (actual[:, :, use] - first[use]) - pred * move[use]
    np.add.at(g, (slice(None), slice(None), k), r * (weight / move[use]))
    err = float(abs(g).max())
    assert err < 1e-11
    for b in (0.0, 0.5, 1.0):
        other = ((rate[:, :, use] - b) ** 2 * weight).sum(-1)
        split = ((delta**2 + (pred - b) ** 2) * weight).sum(-1)
        np.testing.assert_allclose(other, split, rtol=0, atol=1e-11)
    return err


def fit(doc):
    tables, masses, errors = [], [], []
    for t in range(2):
        geo = geometry(doc, t)
        block = []
        for seed in range(5):
            rate, actual = adaptive(doc, t, seed, geo)
            table, mass = project(geo[2], geo[3], rate, doc["table"])
            errors.append(check_projection(geo, rate, actual, table))
            np.testing.assert_array_equal(table[0, 1], table[1, 1])
            block.append(table)
        tables.append(block)
        masses.append(mass)
    return {
        "table": np.array(tables),
        "mass": np.array(masses),
        "normalError": np.array(errors),
        "register": np.array(REGISTER),
        "orders": np.array(forecast.pred.dual.train.SEEDS),
        "candidates": np.array(forecast.CANDIDATES),
        "methods": np.array(forecast.METHODS[:2]),
        "schedules": np.array(forecast.SCHEDULES),
        "source": np.array(3456),
    }


def read(path=PATH):
    with np.load(path) as z:
        table = z["table"]
        assert table.shape == (2, 5, 3, 2, 256) and str(z["register"]) == REGISTER
        assert int(z["source"]) == 3456 and z["normalError"].max() < 1e-11
        assert 0 <= table.min() <= table.max() <= 1
        np.testing.assert_array_equal(table[:, :, 0, 1], table[:, :, 1, 1])
        return table


def commitment(doc, table):
    hashes, errors, missing = [], [], []
    with np.load(PATH) as z:
        reference = z["mass"]
    for t in range(2):
        first, move, cell, mass, _ = geometry(doc, t)
        missing.append(float(mass[reference[t, cell] == 0].sum() / mass.sum()))
        for seed in range(5):
            fixed = first + move * table[t, seed][:, :, cell]
            assert fixed.shape == (3, 2, 256, 9, 64)
            assert fixed.min() >= -1e-12 and fixed.max() <= 1 + 1e-12
            assert not np.where(move == 0, fixed - first, 0).any()
            np.testing.assert_array_equal(fixed[0, 1], fixed[1, 1])
            n, err = forecast.common.factor.panel.prefix.audit(
                np.moveaxis(fixed.reshape(6, 256, 9, 64), 0, -1),
                doc["steps"],
                doc["flips"],
            )
            assert n > 0 and err < 1e-10
            errors.append(float(err))
            hashes.append(forecast.digest(fixed))
    return {"hashes": hashes, "prefixMax": max(errors), "unsupportedMass": missing}


if __name__ == "__main__":
    torch.set_num_threads(1)
    dev = forecast.replay()
    data = fit(dev)
    forecast.pred.model.save(PATH, data)
    print(
        "R3456",
        (data["mass"] > 0).sum(-1),
        data["normalError"].max(),
        commitment(dev, read())["prefixMax"],
    )
