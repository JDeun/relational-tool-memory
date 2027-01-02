"""Discount evidence that repeats another row among the other devices."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_bronzechukar as anchor
import rtm_repair_memodaydory_duskmarchrail as previous_guard
import rtm_repair_memodaydory_lilacgrovefinch as compass
import rtm_repair_memodaydory_tinamourail as common
import rtm_repair_memodaydory_wheatrobin as fit
import torch
from rtm_repair_memodaydory_bronzerail import (
    base,
    cell,
    core,
    d,
    decode,
    g,
    layer,
    layer3,
    live,
    model,
    prior,
    request,
    restart,
    schedule,
    update,
    world,
    z,
)
from rtm_repair_memodaydory_wheatjacana import data, decide, learn_region, literal

SEEDS = range(149101001, 149101005)
RATES = (0.035, 0.115, 0.235, 0.285)
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "old",
    "ee",
    "random",
    "always",
    "soft",
    "past",
    "joint",
    "prior_both",
    "paired_heads",
    "unfiltered",
    "power0",
    "powerhalf",
    "power1",
    "source_read",
    "source_act",
    "cv",
    "hit_power",
    "prob_power",
    "src0",
    "srcpartial",
    "src1",
    "hit_source",
    "limited",
    "limitedhalf",
    "limited1",
    "hit_limited",
    "flat",
    "roll",
    "opposite",
    "flat_fit",
    "flipped",
    "reset",
    "forget",
    "negative",
    "remove",
    "reverse",
    "output",
    "former",
    "guarded",
    "positive",
    "center",
    "rank",
    "geo",
    "direction",
    "peer",
    "peer_same",
)
EXISTING = (
    "raw",
    "adapter",
    "old",
    "matched",
    "quarter",
    "long",
    "hh",
    "random",
    "remove",
    "legacygate",
    "slot",
    "ee",
    "joint",
)


def consensus(arr):
    # path, region, request, readout
    delta = arr - arr[:, :, :, 1:2]
    floor = (delta.sum(0) - delta.max(0)).min(axis=1)
    return [int(v.argmax()) if v.max() > 0 else 1 for v in floor]


def attach(par):
    anchor.attach(par)
    par["answer"] = anchor.optimize({"paired": par["switch"]["fixed"]})
    par["cross"] = consensus(np.asarray(par["switch"]["cross"]))
    return acquisition(par)


def tempered(values, rule, channel=None):
    # Use the original region, even where the chosen power is zero.
    a, p, region = values
    levels = np.asarray(rule, dtype=int)[region]
    tau = levels * 0.5
    if channel is not None:
        channel[:] = tau
        tau = channel
    if np.any((tau != 0) & (tau != 0.5) & (tau != 1)):
        raise ValueError("invalid power")
    base = 0.5 / len(p) + 0.5 * p
    if np.all(tau == 1.0):
        y = a * base
    elif np.all(tau == 0.5):
        y = np.sqrt(a) * base
    elif not np.any(tau):
        y = np.broadcast_to(base, a.shape)
    else:
        y = a.copy()
        y[tau == 0] = 1.0
        np.sqrt(y, out=y, where=tau[:, None] == 0.5)
        y *= base
    return y / y.sum(1, keepdims=True), region, levels


def explicit_power(parts, w, x, rule):
    # Independent direct implementation, matching the literal baseline's slot prior.
    n = x.shape[1]
    u = np.full(n, 1.0 / n)
    mass = w[1:].sum()
    prior = sum(w[k] * parts[k] for k in (1, 2, 3)) / mass if mass > 0.0 else u
    out = []
    regions = []
    selected = []
    for i in range(len(x)):
        row = np.delete(x, i, 0).prod(0)
        if row.sum() <= 0:
            raise ValueError("empty evidence")
        ratio = (row * prior).sum() / (row * u).sum()
        area = 2 * int(np.round(ratio, 12) > 1) + int(
            np.round((row / row.sum()).max(), 12) > 0.5
        )
        k = rule[area]
        power = np.ones_like(row) if k == 0 else np.sqrt(row) if k == 1 else row
        y = power * (u + prior)
        out.append(y / y.sum())
        regions.append(area)
        selected.append(k)
    return np.stack(out), np.asarray(regions), np.asarray(selected)


def learn_power(scores):
    # trajectories x regions x power choices, index 2 is ordinary shared evidence
    t = np.asarray(scores, dtype=np.int64)
    assert t.shape == (24, 4, 3)
    d = t - t[:, :, 2:3]
    bottom = d.sum(0) - d.max(0)
    rule = [2 - int(row[::-1].argmax()) if row.max() > 0 else 2 for row in bottom]
    return rule, bottom.tolist()


def learn_brier(squares):
    loss = np.asarray(squares, dtype=float) / 4.0
    assert loss.shape == (24, 4, 3)
    d = loss[:, :, 2:3] - loss
    floor = np.round(d.sum(0) - d.max(0), 10)
    return [
        2 - int(x[::-1].argmax()) if x.max() > 0 else 2 for x in floor
    ], floor.tolist()


def learn_switch(system, par, seed, rate):
    net, rho, k, wires = system[3:]
    rng = np.random.default_rng(seed + 20000)
    sr = np.random.default_rng(seed + 60000)
    pre = common.core.setup(net)
    rows = np.zeros((24, 4, 3), dtype=int)

    cross = np.zeros((24, 4, 3, 3), int)
    sizes = np.zeros((24, 4), dtype=int)
    counts = []
    power_hits = np.zeros_like(rows)
    square = np.zeros_like(rows, dtype=float)
    geo_hits = np.zeros_like(rows)
    geo_square = np.zeros_like(square)
    peer_hits = np.zeros_like(rows)
    peer_square = np.zeros_like(square)
    source_hits = np.zeros_like(rows)
    source_square = np.zeros_like(square)
    center_hits = np.zeros_like(rows)
    center_square = np.zeros_like(square)
    former_hits = np.zeros_like(rows)
    former_square = np.zeros_like(square)
    limited_hits = np.zeros_like(rows)
    limited_square = np.zeros_like(square)
    flat_hits = np.zeros_like(rows)
    flat_square = np.zeros_like(square)
    for i in range(24):
        u = (17 * i + 1) % 22
        v = (u + 8) % 22
        h = (u + 15) % 22
        old, notes = common.layer.history(rng, wires, u, rate)
        ctx = common.restart(common.layer.start(net, k, old, notes, par), par)
        for mode in (u, v, h, u if i % 2 else h):
            dev, cue, event, rank = fit.soft_sample(rng, sr, system, mode, rate)
            x = common.world.likelihood(common.g.evidence(net, k, event, cue), par)
            values = data(common.world.slots(ctx), common.decode(ctx[3]), x)
            view = common.core.prepare(pre, event)
            banks = []
            tabs = []
            for j in (0, 1, 2):
                vals, region, _ = decide(values, [j] * 4)
                tab = common.live.predict(vals, rho, cue, par, True)
                tabs.append(tab)
                banks.append(common.core.Channel(pre, view, tab))
            requests = [common.request(bank, dev, event, rank) for bank in banks]
            power_banks = []
            for k0 in range(3):
                vals, r, _ = tempered(values, [k0] * 4)
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                power_banks.append(common.core.Channel(pre, view, t))
                if k0 == 2:
                    np.testing.assert_array_equal(t, tabs[1])
            trial_requests = [
                common.request(cell, dev, event, rank) for cell in power_banks
            ]
            np.testing.assert_array_equal(trial_requests[2], requests[1])
            limited_banks = []
            for k0 in range(3):
                vals, r, _ = independent_source(values, x, [k0] * 4)
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                limited_banks.append(common.core.Channel(pre, view, t))
                if k0 == 0:
                    np.testing.assert_array_equal(t, tabs[1])
            limited_requests = [
                common.request(cell, dev, event, rank) for cell in limited_banks
            ]
            np.testing.assert_array_equal(limited_requests[0], requests[1])
            geo_banks = []
            for k0 in range(3):
                vals, r, _ = symmetric(values, x, [k0] * 4)
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                geo_banks.append(common.core.Channel(pre, view, t))
                if k0 == 0:
                    np.testing.assert_array_equal(t, tabs[1])
            geo_requests = [
                common.request(cell, dev, event, rank) for cell in geo_banks
            ]
            np.testing.assert_array_equal(geo_requests[0], requests[1])
            peer_banks = []
            for k0 in range(3):
                vals, r, _ = peers(values, x, [k0] * 4)
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                peer_banks.append(common.core.Channel(pre, view, t))
                if k0 == 0:
                    np.testing.assert_array_equal(t, tabs[1])
            peer_requests = [
                common.request(cell, dev, event, rank) for cell in peer_banks
            ]
            np.testing.assert_array_equal(peer_requests[0], requests[1])
            source_banks = []
            for k0 in range(3):
                vals, r, _ = similar(values, x, [k0] * 4)
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                source_banks.append(common.core.Channel(pre, view, t))
                if k0 == 0:
                    np.testing.assert_array_equal(t, tabs[1])
            source_requests = [
                common.request(cell, dev, event, rank) for cell in source_banks
            ]
            np.testing.assert_array_equal(source_requests[0], requests[1])
            center_banks = []
            for k0 in range(3):
                vals, r, _ = dissonance(values, x, [k0] * 4)
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                center_banks.append(common.core.Channel(pre, view, t))
                if k0 == 0:
                    np.testing.assert_array_equal(t, tabs[1])
            center_requests = [
                common.request(cell, dev, event, rank) for cell in center_banks
            ]
            np.testing.assert_array_equal(center_requests[0], requests[1])
            former_banks = []
            for k0 in range(3):
                vals, r, _ = original_source(values, x, [k0] * 4)
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                former_banks.append(common.core.Channel(pre, view, t))
                if k0 == 0:
                    np.testing.assert_array_equal(t, tabs[1])
            former_requests = [
                common.request(cell, dev, event, rank) for cell in former_banks
            ]
            np.testing.assert_array_equal(former_requests[0], requests[1])
            flat_banks = []
            for k0 in range(3):
                vals, r, _ = dissonance(values, x, [k0] * 4, policy="flat")
                np.testing.assert_array_equal(r, region)
                t = common.live.predict(vals, rho, cue, par, True)
                flat_banks.append(common.core.Channel(pre, view, t))
                if k0 == 0:
                    np.testing.assert_array_equal(t, tabs[1])
            flat_requests = [
                common.request(cell, dev, event, rank) for cell in flat_banks
            ]
            np.testing.assert_array_equal(flat_requests[0], requests[1])
            records = {}
            for q in (
                requests
                + trial_requests
                + source_requests
                + peer_requests
                + geo_requests
                + limited_requests
                + flat_requests
                + former_requests
                + center_requests
            ):
                if q.tobytes() not in records:
                    records[q.tobytes()] = common.z.execute(dev, event, q)
            counts.append(
                fit.fit.count(
                    requests
                    + trial_requests
                    + source_requests
                    + peer_requests
                    + geo_requests
                    + limited_requests
                    + flat_requests
                    + former_requests
                    + center_requests
                )
            )
            assert len(records) == counts[-1][1]
            truth, side, seen = common.g.c.query(dev, dev.task)
            sizes[i] += np.bincount(region, minlength=4)
            for j, (q, bank) in enumerate(zip(requests, banks, strict=True)):
                rec = records[q.tobytes()]
                val = bank.update(rec).round(12)
                pred = common.g.c.infer(common.g.c.take(val, dev.task), side, seen)
                hit = (pred == truth).all(-1).sum(1)
                np.add.at(rows[i, :, j], region, hit)
                for l, q0 in enumerate(requests):
                    if np.array_equal(q, q0):
                        fixed_hit = hit
                    else:
                        resp = records[q0.tobytes()]
                        other = (
                            common.core.Channel(pre, view, tabs[j])
                            .update(resp)
                            .round(12)
                        )
                        alt = common.g.c.infer(
                            common.g.c.take(other, dev.task), side, seen
                        )
                        fixed_hit = (alt == truth).all(-1).sum(1)
                        same = q == q0
                        np.testing.assert_array_equal(alt[same], pred[same])
                    np.add.at(cross[i, :, l, j], region, fixed_hit)
            for k0, (cell0, q0) in enumerate(
                zip(power_banks, trial_requests, strict=True)
            ):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(power_hits[i, :, k0], region, hit)
                np.add.at(square[i, :, k0], region, sq)
            for k0, (cell0, q0) in enumerate(zip(geo_banks, geo_requests, strict=True)):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(geo_hits[i, :, k0], region, hit)
                np.add.at(geo_square[i, :, k0], region, sq)
            for k0, (cell0, q0) in enumerate(
                zip(peer_banks, peer_requests, strict=True)
            ):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(peer_hits[i, :, k0], region, hit)
                np.add.at(peer_square[i, :, k0], region, sq)
            for k0, (cell0, q0) in enumerate(
                zip(source_banks, source_requests, strict=True)
            ):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(source_hits[i, :, k0], region, hit)
                np.add.at(source_square[i, :, k0], region, sq)
            for k0, (cell0, q0) in enumerate(
                zip(center_banks, center_requests, strict=True)
            ):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(center_hits[i, :, k0], region, hit)
                np.add.at(center_square[i, :, k0], region, sq)
            for k0, (cell0, q0) in enumerate(
                zip(former_banks, former_requests, strict=True)
            ):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(former_hits[i, :, k0], region, hit)
                np.add.at(former_square[i, :, k0], region, sq)
            for k0, (cell0, q0) in enumerate(
                zip(limited_banks, limited_requests, strict=True)
            ):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(limited_hits[i, :, k0], region, hit)
                np.add.at(limited_square[i, :, k0], region, sq)
            for k0, (cell0, q0) in enumerate(
                zip(flat_banks, flat_requests, strict=True)
            ):
                val = cell0.update(records[q0.tobytes()]).round(12)
                sign = common.g.c.take(val, dev.task)
                pred = common.g.c.infer(sign, side, seen)
                hit = (pred == truth).all(-1).sum(1)
                sq = ((sign - truth.prod(-1)) ** 2).sum(-1)
                np.add.at(flat_hits[i, :, k0], region, hit)
                np.add.at(flat_square[i, :, k0], region, sq)
            like = common.g.evidence(net, k, records[requests[1].tobytes()], cue)
            ctx = common.advance("external", ctx, None, like, par, banks[1], 0)
    assert sizes.sum() == 1536 and (rows <= 4 * sizes[:, :, None]).all()
    fixed = cross[:, :, 1, :]
    np.testing.assert_array_equal(rows, np.diagonal(cross, axis1=2, axis2=3))
    local = [learn_region(rows[:, j]) for j in range(4)]
    pooled = learn_region(rows.sum(1))
    np.testing.assert_array_equal(rows[:, :, 1], fixed[:, :, 1])
    assert (fixed <= 4 * sizes[:, :, None]).all()
    np.testing.assert_array_equal(power_hits[:, :, 2], rows[:, :, 1])
    np.testing.assert_array_equal(geo_hits[:, :, 0], rows[:, :, 1])
    np.testing.assert_array_equal(geo_square[:, :, 0], square[:, :, 2])
    np.testing.assert_array_equal(peer_hits[:, :, 0], rows[:, :, 1])
    np.testing.assert_array_equal(peer_square[:, :, 0], square[:, :, 2])
    np.testing.assert_array_equal(source_hits[:, :, 0], rows[:, :, 1])
    np.testing.assert_array_equal(source_square[:, :, 0], square[:, :, 2])
    np.testing.assert_array_equal(center_hits[:, :, 0], rows[:, :, 1])
    np.testing.assert_array_equal(center_square[:, :, 0], square[:, :, 2])
    np.testing.assert_array_equal(former_hits[:, :, 0], rows[:, :, 1])
    np.testing.assert_array_equal(former_square[:, :, 0], square[:, :, 2])
    np.testing.assert_array_equal(limited_hits[:, :, 0], rows[:, :, 1])
    np.testing.assert_array_equal(limited_square[:, :, 0], square[:, :, 2])
    np.testing.assert_array_equal(flat_hits[:, :, 0], rows[:, :, 1])
    np.testing.assert_array_equal(flat_square[:, :, 0], square[:, :, 2])
    return {
        "peer_hits": peer_hits.tolist(),
        "peer_square": peer_square.tolist(),
        "geo_hits": geo_hits.tolist(),
        "geo_square": geo_square.tolist(),
        "center_hits": center_hits.tolist(),
        "center_square": center_square.tolist(),
        "former_hits": former_hits.tolist(),
        "former_square": former_square.tolist(),
        "flat_hits": flat_hits.tolist(),
        "flat_square": flat_square.tolist(),
        "limited_hits": limited_hits.tolist(),
        "limited_square": limited_square.tolist(),
        "source_hits": source_hits.tolist(),
        "source_square": source_square.tolist(),
        "power_hits": power_hits.tolist(),
        "square": square.tolist(),
        "cross": cross.tolist(),
        "fixed": fixed.tolist(),
        "groups": local,
        "pooled": pooled,
        "rule": [r["choice"] for r in local],
        "devices": sizes.tolist(),
        "paired": rows.tolist(),
        "counts": counts,
    }


def train(system, D, seed, rate):
    par = fit.train_routes(system, D, seed, rate)
    par["switch"] = learn_switch(system, par, seed, rate)
    return attach(par)


def choose_pair(counts, diagonal=False):
    # (training trajectory, region, request, interpretation)
    raw = np.asarray(counts, dtype=np.int64)
    if raw.ndim != 4 or raw.shape[1:] != (4, 3, 3) or len(raw) < 2:
        raise ValueError("expected training paths and four 3x3 tables")
    gain = raw - raw[:, :, 1:2, 1:2]
    score = gain.sum(axis=0) - gain.max(axis=0)
    options = [(j, j) for j in range(3)]
    if not diagonal:
        options.extend((a, r) for a in range(3) for r in range(3) if a != r)
    cols = []
    for band in score:
        best = max(options, key=lambda pair, band=band: int(band[pair]))
        cols.append(best if band[best] > 0 else (1, 1))
    return np.array(cols, dtype=np.int64), score


def heldout_pair(counts):
    counts = np.asarray(counts, dtype=np.int64)
    assert counts.shape == (24, 4, 3, 3)
    full, _ = choose_pair(counts)
    same, _ = choose_pair(counts, True)
    zone = np.arange(4)
    folds = []
    for loc in range(6):
        mask = np.arange(24) // 4 == loc
        kept = counts[~mask]
        test = counts[mask].sum(0)
        a, _ = choose_pair(kept)
        b, _ = choose_pair(kept, True)
        folds.append(test[zone, a[:, 0], a[:, 1]] - test[zone, b[:, 0], b[:, 1]])
    d = np.stack(folds)
    margin = d.sum(0) - d.max(0)
    safer = np.where((margin > 0)[:, None], full, same)
    return safer, d, margin


def acquisition(par):
    counts = np.asarray(par["switch"]["cross"], dtype=np.int64)
    par["acquire"] = anchor.optimize({"paired": counts[:, :, :, 1]})
    par["all_readers"] = consensus(counts.swapaxes(2, 3))
    pair, bounds = choose_pair(counts)
    same, _ = choose_pair(counts, True)
    np.testing.assert_array_equal(same[:, 0], par["robust"])
    par["paired_request"], par["paired_read"] = pair.T.tolist()
    par["bounds"] = bounds.tolist()
    safer, held, low = heldout_pair(counts)
    par["cv_request"], par["cv_read"] = safer.T.tolist()
    par["held"] = held.tolist()
    par["held_floor"] = low.tolist()
    par["hit_power"], par["power_floor"] = learn_power(par["switch"]["power_hits"])
    par["power"], par["brier_floor"] = learn_brier(par["switch"]["square"])
    par["flat"], par["flat_floor"] = select_absent(
        -np.asarray(par["switch"]["flat_square"]) / 4.0
    )
    par["hit_limited"], par["limited_hits_floor"] = select_absent(
        par["switch"]["limited_hits"]
    )
    par["limited"], par["limited_floor"] = select_absent(
        -np.asarray(par["switch"]["limited_square"]) / 4.0
    )
    par["hit_source"], par["source_hits_floor"] = select_absent(
        par["switch"]["source_hits"]
    )
    par["source"], par["source_floor"] = select_absent(
        -np.asarray(par["switch"]["source_square"]) / 4.0
    )
    par["peer"], par["peer_floor"] = select_absent(
        -np.asarray(par["switch"]["peer_square"]) / 4.0
    )
    par["former"], par["former_floor"] = select_absent(
        -np.asarray(par["switch"]["former_square"]) / 4.0
    )
    par["center"], par["center_floor"] = select_absent(
        -np.asarray(par["switch"]["center_square"]) / 4.0
    )
    par["geo"], par["geo_floor"] = select_absent(
        -np.asarray(par["switch"]["geo_square"]) / 4.0
    )
    par["use_forward"], par["direction_floor"] = compass.tune(
        {
            "source_square": par["switch"]["geo_square"],
            "center_square": par["switch"]["center_square"],
        },
        par["geo"],
    )
    par["guarded"] = [0, 0, *par["former"][2:]]
    return par


def policies(par, name):
    fixed = par["answer"]
    task = par["acquire"]
    half = [1] * 4
    if name == "unfiltered":
        return par["paired_request"], par["paired_read"]
    a, r = par["cv_request"], par["cv_read"]
    special = {
        "same_request": (a, a),
        "same_read": (r, r),
        "pair_action": (a, half),
        "pair_answer": (half, r),
        "immediate": (task, half),
        "standard": (half, fixed),
        "cross_read": (half, par["cross"]),
        "learn_both": (fixed, fixed),
        "learn_action": (fixed, half),
        "prior_both": (par["robust"], par["robust"]),
        "action_read": (half, task),
        "paired_heads": (task, fixed),
        "together": (task, task),
        "all_readers": (par["all_readers"], half),
        "flipped": (a[::-1], r[::-1]),
    }
    if name in special:
        return special[name]
    if name in (
        "always",
        "past",
        "soft",
        "ratio",
        "pooled",
        "winner",
        "local",
        "stable",
        "reversegate",
    ):
        old = anchor.rule_for(par, name)
        return old, old
    return a, r


def matches(params, name):
    return name in ("table", "full", "external")


def one_absent(x):
    # row i's own cue must be absent in both polynomial coefficients
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("invalid likelihood rows")
    n, m = x.shape
    avg = x.mean(1)
    left = np.empty_like(x)
    slope = np.empty_like(x)
    left[0] = 1.0
    slope[0] = 0.0
    for j in range(n - 1):
        left[j + 1] = left[j] * x[j]
        slope[j + 1] = slope[j] * x[j] + avg[j] * left[j]
    q = np.ones(m)
    t = np.zeros(m)
    for j in range(n - 1, -1, -1):
        slope[j] = (slope[j] * q + left[j] * t) / (n - 1)
        left[j] *= q
        t = t * x[j] + avg[j] * q
        q *= x[j]
    return left, slope


def literal_absent(x):
    n = len(x)
    # Enumerate each ordered pair of distinct omitted rows.
    rows = np.arange(n)
    i, j = np.where(~np.eye(n, dtype=bool))
    keep = (rows[None, :] != i[:, None]) & (rows[None, :] != j[:, None])
    rest = rows[np.nonzero(keep)[1]].reshape(n, n - 1, n - 2)
    return (x[rest].prod(axis=2) * x.mean(1)[j].reshape(n, n - 1, 1)).mean(axis=1)


def mixed_source(values, x, rule, channel=None):
    a, p, region = values
    levels = np.asarray(rule, dtype=int)[region]
    e = levels * 0.5
    if channel is not None:
        channel[:] = e
        e = channel
    if np.any((e != 0) & (e != 0.5) & (e != 1)):
        raise ValueError("invalid source weight")
    m = 0.5 / len(p) + 0.5 * p
    if not np.any(e):
        y = a * m
    else:
        _, b = one_absent(x)
        y = ((1.0 - e[:, None]) * a + e[:, None] * b) * m
    norm = y.sum(1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError("empty evidence")
    return y / norm, region, levels


def select_absent(benefits):
    d = np.asarray(benefits, dtype=float)
    assert d.shape == (24, 4, 3)
    d = d - d[:, :, 0:1]
    floor = np.round(d.sum(0) - d.max(0), 10)
    return [int(s.argmax()) if s.max() > 0.0 else 0 for s in floor], floor.tolist()


def literal_source(parts, w, x, rule):
    n = x.shape[1]
    mass = w[1:].sum()
    prior = (
        sum(w[k] * parts[k] for k in (1, 2, 3)) / mass
        if mass > 0.0
        else np.full(n, 1.0 / n)
    )
    a = np.stack([np.delete(x, i, 0).prod(0) for i in range(len(x))])
    s = a.sum(1)
    area = 2 * (np.round((a * prior).sum(1) * n / s, 12) > 1).astype(int) + (
        np.round(a.max(1) / s, 12) > 0.5
    )
    level = np.asarray(rule)[area]
    e = level[:, None] / 2
    y = ((1 - e) * a + e * literal_absent(x)) * (prior + 1 / n)
    return y / y.sum(1, keepdims=True), area, level


def independent_source(values, x, rule, channel=None):
    # Expected replacement count e in {0, .5, 1}. For each other row u=e/(n-1).
    a, p, region = values
    levels = np.asarray(rule, dtype=int)[region]
    e = levels * 0.5
    if channel is not None:
        channel[:] = e
        e = channel
    if np.any((e != 0) & (e != 0.5) & (e != 1)):
        raise ValueError("invalid expectation")
    if not np.any(e):
        product = a
    else:
        product = a.copy()
        avg = x.mean(axis=1, keepdims=True)
        for h in (0.5, 1.0):
            take = e == h
            if np.any(take):
                u = h / (len(x) - 1)
                z = (1 - u) * x + u * avg
                product[take] = common.previous.previous.excluded_product(z)[take]
    y = product * (0.5 / len(p) + 0.5 * p)
    return y / y.sum(1, keepdims=True), region, levels


def explicit_independent(parts, w, x, rule):
    m = x.shape[1]
    total = w[1:].sum()
    prior = (
        sum(w[k] * parts[k] for k in (1, 2, 3)) / total
        if total > 0
        else np.full(m, 1.0 / m)
    )
    raw = np.stack([np.delete(x, i, 0).prod(0) for i in range(len(x))])
    s = raw.sum(1)
    region = 2 * (np.round((raw * prior).sum(1) * m / s, 12) > 1).astype(int) + (
        np.round(raw.max(1) / s, 12) > 0.5
    )
    level = np.asarray(rule)[region]
    out = []
    for i, k in enumerate(level):
        z = np.delete(x, i, 0)
        u = k / (2 * len(z))
        out.append(((1 - u) * z + u * z.mean(axis=1, keepdims=True)).prod(0))
    y = np.stack(out) * (prior + 1.0 / m)
    return y / y.sum(1, keepdims=True), region, level


def original_source(values, x, rule, channel=None):
    a, p, region = values
    levels = np.asarray(rule, dtype=int)[region]
    strength = levels * 0.5
    if channel is not None:
        channel[:] = strength
        strength = channel
    if np.any((strength != 0) & (strength != 0.5) & (strength != 1)):
        raise ValueError("invalid strength")
    m = x.mean(axis=1)
    if not (m > 0.0).all():
        raise ValueError("empty likelihood row")
    rate = 1.0 / (1.0 + (x @ p) / m)
    result = a.copy()
    for s in (0.5, 1.0):
        use = strength == s
        if not use.any():
            continue
        u = s * rate[:, None]
        z = (1 - u) * x + u * m[:, None]
        result[use] = common.previous.previous.excluded_product(z)[use]
    result *= 0.5 / len(p) + 0.5 * p
    return result / result.sum(1, keepdims=True), region, levels


def dissonance(values, x, rule, channel=None, policy="target", all_rows=False):
    a, p, region = values
    levels = np.asarray(rule, dtype=int)[region]
    strength = levels * 0.5
    if channel is not None:
        channel[:] = strength
        strength = channel
    if np.any((strength != 0) & (strength != 0.5) & (strength != 1)):
        raise ValueError("invalid strength")
    if policy not in ("target", "flat", "roll", "reverse"):
        raise ValueError(policy)
    m = x.mean(axis=1)
    if not (m > 0.0).all():
        raise ValueError("empty likelihood row")
    result = a.copy()
    rows = np.arange(len(x))
    idx = rows if all_rows else np.flatnonzero(strength)
    if idx.size:
        r = 1.0 / (1.0 + (x @ p) / m)
        pos = np.arange(len(x) - 1)
        j = pos + (pos >= idx[:, None])
        rv = r[j]
        diff = rv - rv.mean(axis=1, keepdims=True)
        if policy == "roll":
            diff = np.roll(diff, 1, axis=1)
        elif policy == "reverse":
            diff = -diff
        elif policy == "flat":
            diff.fill(0)
        u = (strength[idx, None] * (1.0 + diff) * 0.5)[:, :, None]
        result[idx] = ((1.0 - u) * x[j] + u * m[j, None]).prod(axis=1)
    result *= 0.5 / len(p) + 0.5 * p
    return result / result.sum(1, keepdims=True), region, levels


def direct_disagreement(parts, w, x, rule):
    m = x.shape[1]
    total = w[1:].sum()
    prior = (
        sum(w[k] * parts[k] for k in (1, 2, 3)) / total
        if total > 0
        else np.full(m, 1.0 / m)
    )
    raw = np.stack([np.delete(x, i, 0).prod(0) for i in range(len(x))])
    s = raw.sum(1)
    region = 2 * (np.round((raw * prior).sum(1) * m / s, 12) > 1).astype(int) + (
        np.round(raw.max(1) / s, 12) > 0.5
    )
    level = np.asarray(rule)[region]
    out = []
    for i, k in enumerate(level):
        z = np.delete(x, i, 0)
        mu = z.mean(1)
        if not np.all(mu > 0.0):
            raise ValueError("empty likelihood row")
        v = mu / (mu + z @ prior)
        u = (0.25 * k * (v + (1.0 - v.mean())))[:, None]
        out.append(((1 - u) * z + u * z.mean(axis=1, keepdims=True)).prod(0))
    y = np.stack(out) * (prior + 1.0 / m)
    return y / y.sum(1, keepdims=True), region, level


def symmetric(values, x, rule, channel=None, method="factors"):
    # Compare the exact two-direction model before measuring any shortened path.
    a, p, region = values
    level = np.asarray(rule, dtype=int)[region]
    strength = 0.5 * level
    if channel is not None:
        channel[:] = strength
        strength = channel
    if np.any((strength != 0) & (strength != 0.5) & (strength != 1)):
        raise ValueError("invalid strength")
    m = x.mean(1)
    if not (m > 0.0).all():
        raise ValueError("empty likelihood row")
    result = a.copy()
    idx = np.flatnonzero(strength)
    if idx.size:
        rate = 1.0 / (1.0 + (x / m[:, None]) @ p)
        other = np.arange(len(x) - 1)
        j = other + (other >= idx[:, None])
        r = rate[j]
        h = r - r.mean(axis=1, keepdims=True)
        base = 0.5 * strength[idx, None]
        if method == "roll":
            h = np.roll(h, 1, axis=1)
        if method == "swap":
            h = -h
        ux = (base * (1.0 + h))[:, :, None]
        uy = (base * (1.0 - h))[:, :, None]
        # Divide each factor by its candidate-independent row mean.
        y = (x / m[:, None])[j]
        mean = 1.0
        left = (1.0 - ux) * y + ux * mean
        right = (1.0 - uy) * y + uy * mean
        if method == "products":
            z = np.sqrt(left.prod(1) * right.prod(1))
            if np.any(~np.isfinite(z)) or np.any(
                z < np.sqrt(np.finfo(np.float64).tiny)
            ):
                s = 0.5 * (np.log(left).sum(1) + np.log(right).sum(1))
                z = np.exp(s - s.max(axis=1, keepdims=True))
        elif method in ("factors", "roll", "swap"):
            z = np.sqrt(left * right).prod(1)
        elif method == "stable":
            s = 0.5 * (np.log(left).sum(1) + np.log(right).sum(1))
            z = np.exp(s - s.max(axis=1, keepdims=True))
        else:
            raise ValueError(method)
        result[idx] = z
    result *= 0.5 / len(p) + 0.5 * p
    return result / result.sum(1, keepdims=True), region, level


def literal_pool(parts, w, x, rule):
    n = x.shape[1]
    prior = (
        sum(w[j] * parts[j] for j in (1, 2, 3)) / sum(w[1:])
        if sum(w[1:])
        else np.full(n, 1.0 / n)
    )
    raw = np.stack([np.delete(x, i, 0).prod(0) for i in range(len(x))])
    total = raw.sum(1)
    region = 2 * (np.round((raw * prior).sum(1) * n / total, 12) > 1).astype(int) + (
        np.round(raw.max(1) / total, 12) > 0.5
    )
    levels = np.asarray(rule)[region]
    dist = []
    for i, lev in enumerate(levels):
        y = np.delete(x, i, 0)
        if not lev:
            q = raw[i] * (prior + 1.0 / n)
        else:
            m = y.mean(1)
            if not (m > 0).all():
                raise ValueError("empty likelihood row")
            rate = m / (m + y @ prior)
            alpha = 0.25 * lev
            base = (1.0 - alpha) * y + alpha * m[:, None]
            diff = alpha * (rate - rate.mean())[:, None] * (m[:, None] - y)
            log = 0.5 * (np.log(base + diff) + np.log(base - diff)).sum(0)
            q = (prior + 1.0 / n) * np.exp(log - log.max())
        dist.append(q / q.sum())
    return np.stack(dist), region, levels


def peer_rates(y, idx, j):
    zero = y == 0.0
    count = zero.sum(0)
    ni = count - zero[idx]
    nij = ni[:, None, :] - zero[j]
    safe = np.where(zero, 1.0, y)
    # With 16 rows, excluding factors smaller than 1e-15 here
    # bounds every nonzero partial product away from FP64 underflow.
    if safe.min() >= 1.0e-15 and safe.shape == (16, 35):
        residue = safe.prod(0) / safe[idx]
        denom = np.where(nij == 0, residue[:, None, :] / safe[j], 0.0).sum(2)
        one = np.where(ni == 0, residue, 0.0).sum(1)[:, None]
        return np.divide(
            denom, denom + one, out=np.full_like(denom, 0.5), where=denom > 0.0
        )
    logs = np.log(safe)
    residue = logs.sum(0) - logs[idx]
    logti = np.logaddexp.reduce(np.where(ni == 0, residue, -np.inf), axis=1)
    logtij = np.logaddexp.reduce(
        np.where(nij == 0, residue[:, None, :] - logs[j], -np.inf), axis=2
    )
    ok = np.isfinite(logtij)
    num = np.where(ok, logtij, 0.0)
    return np.where(ok, np.exp(num - np.logaddexp(num, logti[:, None])), 0.5)


def peers(values, x, rule, channel=None, policy="target"):
    raw, p, region = values
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("invalid evidence")
    m = x.mean(1)
    if not (m > 0.0).all() or not np.isfinite(m).all():
        raise ValueError("empty likelihood row")
    y = x / m[:, None]
    if np.any((y == 0) & (x > 0)):
        raise ValueError("row scaling lost support")
    level = np.asarray(rule, dtype=int)[region]
    strength = 0.5 * level
    if channel is not None:
        channel[:] = strength
        strength = channel
    if not np.isin(strength, [0.0, 0.5, 1.0]).all():
        raise ValueError("invalid strength")
    result = raw.copy()
    idx = np.flatnonzero(strength)
    if idx.size:
        pos = np.arange(len(y) - 1)
        j = pos + (pos >= idx[:, None])
        r = peer_rates(y, idx, j) if policy != "history" else (1.0 / (1.0 + y @ p))[j]
        diff = r - r.mean(1, keepdims=True)
        if policy == "reverse":
            diff = -diff
        elif policy == "roll":
            diff = np.roll(diff, 1, axis=1)
        elif policy == "flat":
            diff.fill(0.0)
        elif policy not in ("target", "history"):
            raise ValueError(policy)
        u = (0.5 * strength[idx, None] * (1.0 + diff))[:, :, None]
        result[idx] = ((1.0 - u) * y[j] + u).prod(1)
    result *= 0.5 / len(p) + 0.5 * p
    total = result.sum(1, keepdims=True)
    if not (total > 0.0).all():
        raise ValueError("empty unadjusted product")
    return result / total, region, level


def literal_peers(parts, w, x, rule):
    n = x.shape[1]
    total = w[1:].sum()
    prior = (
        sum(w[k] * parts[k] for k in (1, 2, 3)) / total
        if total > 0
        else np.full(n, 1.0 / n)
    )
    raw = np.stack([np.delete(x, i, 0).prod(0) for i in range(len(x))])
    s = raw.sum(1)
    if (s <= 0).any():
        raise ValueError("empty unadjusted product")
    region = 2 * (np.round((raw * prior).sum(1) * n / s, 12) > 1).astype(int) + (
        np.round(raw.max(1) / s, 12) > 0.5
    )
    level = np.asarray(rule)[region]
    out = raw.copy()
    for i in np.flatnonzero(level):
        z = np.delete(x, i, 0)
        m = z.mean(1)
        if not (m > 0).all():
            raise ValueError("empty likelihood row")
        rest = common.previous.previous.excluded_product(z)
        weight = rest.sum(1, keepdims=True)
        f = np.divide(rest, weight, out=np.full_like(rest, 1.0 / n), where=weight > 0.0)
        r = m / (m + (z * f).sum(1))
        u = (0.25 * level[i] * (1.0 + r - r.mean()))[:, None]
        out[i] = ((1 - u) * z + u * m[:, None]).prod(0)
    out *= prior + 1.0 / n
    return out / out.sum(1, keepdims=True), region, level


def similarity_rates(y, idx, j):
    v = y - 1.0
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    v = np.divide(v, norm, out=np.zeros_like(v), where=norm > 1.0e-12)
    g = np.clip(v @ v.T, 0.0, 1.0)
    np.fill_diagonal(g, -1.0)
    best = g.argmax(1)
    a = g[np.arange(len(g)), best].copy()
    g[np.arange(len(g)), best] = -1.0
    b = g.max(axis=1)
    return np.where(best[j] == idx[:, None], b[j], a[j])


def similar(values, x, rule, channel=None, policy="target"):
    raw, p, region = values
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("invalid evidence")
    m = x.mean(1)
    if not (m > 0.0).all() or not np.isfinite(m).all():
        raise ValueError("empty likelihood row")
    y = x / m[:, None]
    if np.any((y == 0) & (x > 0)):
        raise ValueError("row scaling lost support")
    level = np.asarray(rule, dtype=int)[region]
    strength = 0.5 * level
    if channel is not None:
        channel[:] = strength
        strength = channel
    if not np.isin(strength, [0.0, 0.5, 1.0]).all():
        raise ValueError("invalid strength")
    result = raw.copy()
    idx = np.flatnonzero(strength)
    if idx.size:
        pos = np.arange(len(y) - 1)
        j = pos + (pos >= idx[:, None])
        r = (
            similarity_rates(y, idx, j)
            if policy != "history"
            else (1.0 / (1.0 + y @ p))[j]
        )
        diff = r - r.mean(1, keepdims=True)
        if policy == "reverse":
            diff = -diff
        elif policy == "roll":
            diff = np.roll(diff, 1, axis=1)
        elif policy == "flat":
            diff.fill(0.0)
        elif policy not in ("target", "history"):
            raise ValueError(policy)
        u = (0.5 * strength[idx, None] * (1.0 + diff))[:, :, None]
        result[idx] = ((1.0 - u) * y[j] + u).prod(1)
    result *= 0.5 / len(p) + 0.5 * p
    total = result.sum(1, keepdims=True)
    if not (total > 0.0).all():
        raise ValueError("empty unadjusted product")
    return result / total, region, level


def literal_similar(parts, w, x, rule):
    n = x.shape[1]
    total = w[1:].sum()
    prior = (
        sum(w[k] * parts[k] for k in (1, 2, 3)) / total
        if total > 0
        else np.full(n, 1.0 / n)
    )
    raw = np.stack([np.delete(x, i, 0).prod(0) for i in range(len(x))])
    s = raw.sum(1)
    if (s <= 0).any():
        raise ValueError("empty unadjusted product")
    region = 2 * (np.round((raw * prior).sum(1) * n / s, 12) > 1).astype(int) + (
        np.round(raw.max(1) / s, 12) > 0.5
    )
    level = np.asarray(rule)[region]
    out = raw.copy()
    for i in np.flatnonzero(level):
        z = np.delete(x, i, 0)
        m = z.mean(1)
        if not (m > 0).all():
            raise ValueError("empty likelihood row")
        centered = z / m[:, None] - 1.0
        length = np.linalg.norm(centered, axis=1, keepdims=True)
        unit = np.divide(
            centered, length, out=np.zeros_like(centered), where=length > 1.0e-12
        )
        pair = np.clip(unit @ unit.T, 0.0, 1.0)
        np.fill_diagonal(pair, 0.0)
        r = pair.max(1)
        u = (0.25 * level[i] * (1.0 + r - r.mean()))[:, None]
        out[i] = ((1 - u) * z + u * m[:, None]).prod(0)
    out *= prior + 1.0 / n
    return out / out.sum(1, keepdims=True), region, level


def source_pair(par, name):
    if name == "peer":
        return par["peer"], par["peer"]
    if name == "peer_same":
        return par["source"], par["source"]
    if name in ("geo", "direction"):
        return par["geo"], par["geo"]
    if name in ("former", "guarded"):
        return par[name], par[name]
    if name in ("center", "rank"):
        return par["center"], par["center"]
    if name in ("flat", "roll", "opposite", "positive"):
        return par["source"], par["source"]
    if name == "flat_fit":
        return par["flat"], par["flat"]
    if name in ("limited", "hit_limited"):
        return par[name], par[name]
    if name == "limitedhalf":
        return [1] * 4, [1] * 4
    if name == "limited1":
        return [2] * 4, [2] * 4
    if name == "hit_source":
        return par["hit_source"], par["hit_source"]
    if name not in (
        "memory",
        "external",
        "table",
        "full",
        "reset",
        "forget",
        "negative",
        "reverse",
        "output",
        "flipped",
        "src0",
        "srcpartial",
        "src1",
        "source_read",
        "source_act",
    ):
        return None
    rule = par["source"]
    if name == "source_read":
        return [0] * 4, rule
    if name == "source_act":
        return rule, [0] * 4
    if name == "flipped":
        rule = rule[::-1]
    if name in ("src0", "srcpartial", "src1"):
        rule = [{"src0": 0, "srcpartial": 1, "src1": 2}[name]] * 4
    return rule, rule


def power_pair(par, name):
    if name == "hit_power":
        return par["hit_power"], par["hit_power"]
    if name == "prob_power":
        return par["power"], par["power"]
    if name in ("power0", "powerhalf", "power1"):
        tau = [{"power0": 0, "powerhalf": 1, "power1": 2}[name]] * 4
        return tau, tau
    return None


def build(name, system, par, pre, view, ctx, cue, first, row, s, q, draw=None):
    if name in EXISTING:
        tab, bank = anchor.build(
            name, system, par, pre, view, ctx, cue, first, row, s, q, draw
        )
        return tab, bank, tab, bank
    parts = world.slots(ctx)
    x = world.likelihood(first, par)
    if name == "memory":
        bank = base.mem.Recurrent(pre, view, ctx[3])
        w = decode(bank.trace)
    else:
        w = decode(-ctx[3] if name == "negative" else ctx[3])
        if name == "forget":
            w = np.full(4, 0.25)
        if name == "reset":
            w = np.asarray(par["init_weights"])
    if name == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    power = power_pair(par, name)
    source = source_pair(par, name)
    action, rule = (
        source
        if source is not None
        else power
        if power is not None
        else policies(par, name)
    )
    values = None if name == "table" else data(parts, w, x)

    def posterior(r, channel=None):
        if source is not None:
            if name == "table":
                return literal_similar(parts, w, x, r)
            if name in ("peer", "peer_same"):
                return peers(values, x, r, channel)
            if name == "geo":
                return symmetric(values, x, r, channel)
            if name == "direction":
                return compass.hybrid(values, x, r, par["use_forward"], channel)
            if name in ("limited", "limitedhalf", "limited1", "hit_limited"):
                return independent_source(values, x, r, channel)
            if name in ("former", "guarded"):
                return original_source(values, x, r, channel)
            if name == "rank":
                return previous_guard.protect(values, x, r, channel)
            if name in ("flat", "flat_fit", "positive", "center"):
                mode = {"flat": "flat", "flat_fit": "flat", "opposite": "reverse"}.get(
                    name, "target"
                )
                return dissonance(values, x, r, channel, mode)
            return similar(
                values,
                x,
                r,
                channel,
                {"opposite": "reverse", "roll": "roll"}.get(name, "target"),
            )
        if power is not None:
            if name == "table":
                return explicit_power(parts, w, x, r)
            return tempered(values, r, channel)
        if name == "table":
            return literal(parts, w, x, r)
        return decide(values, r, channel)

    def project(vals):
        if name == "table":
            return model.data.task.table(None, system[5], vals, cue, par)
        return live.predict(vals, system[4], cue, par, True)

    channel = bank.s[:, 3, 0, 0] if name == "memory" else None
    act_values, region, levels = posterior(action, channel)
    action_tab = project(act_values)
    if name == "memory":
        bank.install(action_tab)
    else:
        bank = core.Channel(pre, view, action_tab)
    bank.branch = "rr"
    bank.region, bank.levels = region, levels
    if np.array_equal(np.asarray(rule)[region], levels):
        return action_tab, bank, action_tab, bank
    vals, _, _ = posterior(rule)
    if np.array_equal(vals, act_values):
        return action_tab, bank, action_tab, bank
    tab = project(vals)
    if name == "memory":
        # Preserve the actual score path. The recurrent state is reinstalled only
        # after selection, at the point indicated in the calling block.
        return tab, bank, action_tab, bank
    reader = core.Channel(pre, view, tab)
    reader.branch = "rr"
    reader.region, reader.levels = region, levels
    return tab, reader, action_tab, bank


def advance(name, ctx, first, like, par, bank, index):
    method = (
        name
        if name in ("memory", "table") or (name in EXISTING and name != "joint")
        else "external"
    )
    return common.advance(method, ctx, first, like, par, bank, index)


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    net, _rho, k = system[3:6]
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _, pre, coin = reader
    index, draw = next(coin)
    coin_draw = float(draw)
    rank = anchor
    inputs = model.cue(vec, x, params)
    assert np.array_equal(inputs, obs)
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, obs)
    records, out, actlog = {}, {}, {}
    err = 0.0
    counts = []
    for name in arms:
        ctx = st[name]
        cue = (
            adapt if name == "adapter" else obs if name in ("table", "raw") else inputs
        )
        tab, bank, action_tab, action_bank = build(
            name, system, params, pre, view, ctx, cue, first, row, s, q, coin_draw
        )
        if name == "memory":
            ratio = bank.levels.copy()
            area = bank.region.copy()
            np.testing.assert_array_equal(bank.s[:, 3, 0, 0], 0.5 * ratio)
            counts = np.bincount(ratio, minlength=3).tolist()
        if matches(params, name):
            np.testing.assert_array_equal(bank.levels, ratio)
            np.testing.assert_array_equal(bank.region, area)
        if fixed or name == "output":
            j = event.j
        elif name == "full":
            post = cell.direct(cell.posterior(net, event), action_tab)
            j = world.prev.world.best(
                world.prev.world.tied(event, cell.score(net, post, dev, event)), rank
            )
        else:
            j = world.prev.world.best(
                world.prev.world.tied(event, action_bank.score(dev.task, event)), rank
            )
        if name == "memory":
            _, blank, _, blank_action = build(
                "forget", system, params, pre, view, ctx, cue, first, row, s, q
            )
            candidate = request(blank_action, dev, event, rank)
            other = event.j if fixed else candidate
            saved = ctx
            before = bank.read().copy()
            alt_prior = blank_action.read().copy()
        actlog[name] = j
        sig = j.tobytes()
        if sig not in records:
            rec = z.execute(dev, event, j)
            records[sig] = rec, g.evidence(net, k, rec, obs)
        rec, like = records[sig]
        if name == "memory":
            if tab is not action_tab:
                bank.install(tab)
            miss = rec.z == 0

        if name == "full":
            val = cell.answer(net, cell.direct(cell.posterior(net, rec), tab))
        else:
            val = update(name, bank, rec)
        out[name] = val.round(12)
        if matches(params, name):
            assert np.array_equal(j, actlog["memory"])
            assert np.array_equal(
                g.c.take(out[name], dev.task) >= 0,
                g.c.take(out["memory"], dev.task) >= 0,
            )
            err = max(err, float(abs(out[name] - out["memory"]).max()))
        st[name] = advance(name, ctx, first, like, params, bank, index)
        if name in ("power1", "src0"):
            np.testing.assert_array_equal(out[name], out["soft"])
            np.testing.assert_array_equal(j, actlog["soft"])
        if fixed and name in (
            "soft",
            "power0",
            "powerhalf",
            "power1",
            "source_act",
            "source_read",
            "cv",
            "src0",
            "srcpartial",
            "src1",
            "prob_power",
            "hit_power",
            "hit_source",
            "limited",
            "limitedhalf",
            "limited1",
            "hit_limited",
            "flat",
            "roll",
            "opposite",
            "flat_fit",
            "former",
            "guarded",
            "positive",
            "center",
            "rank",
            "geo",
            "direction",
            "peer",
            "peer_same",
        ):
            if name == "source_read":
                np.testing.assert_array_equal(out[name], out["memory"])
            assert np.array_equal(j, actlog["memory"])
            for a, b in zip(st[name], st["memory"], strict=True):
                np.testing.assert_array_equal(a, b)
        if name == "memory":
            assert np.array_equal(bank.trace, st[name][3])
        if matches(params, name):
            assert abs(st[name][3] - st["memory"][3]).max() < 1.0e-10
    assert err < 1e-10
    observed = records.get(other.tobytes())
    rec = observed[0] if observed is not None else z.execute(dev, event, other)
    truth, side, reading = g.c.query(dev, dev.task)

    def good(vals):
        return (
            g.c.infer(g.c.take(vals.round(12), dev.task), side, reading) == truth
        ).all(-1)

    mine = good(out["memory"])
    alt = good(blank.update(rec))
    diff = other != actlog["memory"]
    equal = (before == alt_prior).all(1)
    audit = [
        int(x.sum())
        for mask in (diff, ~diff)
        for x in (mask, mask[:, None] & mine & ~alt, mask[:, None] & alt & ~mine)
    ]
    audit.extend([int(equal.sum()), int((saved[3] != st["memory"][3]).sum())])
    assert sum(counts) == len(miss)
    changed = actlog["ee"] != actlog["memory"]
    different = (g.c.take(out["memory"], dev.task) >= 0) != (
        g.c.take(out["ee"], dev.task) >= 0
    )
    audit.extend(
        [
            index,
            *counts,
            int(changed.sum()),
            int(different.sum()),
            int((different & ~changed[:, None]).sum()),
        ]
    )
    return (*d.e.grade(dev, out, actlog, primary, err), miss, audit)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = g.start(rng, dev)
    event = event._replace(
        due=event.due * rng.choice([0.455, 0.725, 0.945], len(event.i))
    )
    x, _ = g.l.extended(rng, obs, 8)
    u, v, row, _, s, q = layer3.representation(base, head, x)
    return (
        dev,
        obs,
        event,
        x[:, -1, :4].numpy(),
        (u @ d0).sign().numpy(),
        row,
        v.numpy(),
        s,
        q,
    )


def assess(
    system,
    rng,
    u,
    v,
    shift,
    cut,
    params,
    rate,
    fixed,
    sr,
    arms=ARMS,
    primary="memory",
    executor=block,
):
    net, _, k, wires = system[3:]
    old, g0 = layer.history(rng, wires, u, rate)
    p = layer.start(net, k, old, g0, params)
    anchor = None
    start = restart(p, params)
    st = {
        n: (
            (g.reset(p, 35), 0.5)
            if n in ("raw", "adapter")
            else prior.restart(p, params["old"])
            if n == "old"
            else start
        )
        for n in arms
    }
    stable, duration = 2, 2

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary, fixed)

    prefix = []
    for mode in [u] * stable + [v] + [shift] * duration:
        anchor = world.ranks(sr)
        prefix.append(step(st, batch(system, rng, mode, rate)))
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(d.N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        anchor = world.ranks(sr)
        after = batch(system, rng, m, rate)
        stay = batch(system, other, shift, rate)
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
        if len(groups) == 2 and cut == d.N:
            assert np.array_equal(states[0]["random"][3], states[1]["random"][3])
    for name in arms:
        for x, y in zip(groups[0][5][name], groups[1][5][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [live.split(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = d.g.o.total(rows)

    pos = 0 if cut == 0 else 2
    audit = np.array([groups[pos][7], groups[pos + 1][7]]).sum(0).tolist()
    total.update(
        changes=audit,
        stages=[
            {
                name: [
                    int(ok[:, :, 0].sum()),
                    int(ok[:, :, 1].sum()),
                    int(ok.all(-1).sum()),
                ]
                for name, ok in t[1].items()
            }
            for t in prefix
        ],
        actions=[
            {name: int((j != t[3][primary]).sum()) for name, j in t[3].items()}
            for t in prefix
        ],
        prefix_events=[a[7][8:] for a in prefix],
        timeline=[a[7][8:] for a in prefix + groups],
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    with torch.no_grad():
        params = train(system, D, seed, rate)
        params["old"] = prior.train(
            system, D, np.random.default_rng(seed + 30000), rate
        )
        assert params["old"]["eps"] == params["eps"]
        sr = np.random.default_rng(seed + 10000)
        reader = (D, core.setup(system[3]))
        coin = np.random.default_rng(seed + 70000)
        cuts = rng.permutation([0, 16] * 6)
        picked = []
        same = []
        for (u, v, w), cut in zip(
            [(23 + i, 23 + (i + 5) % 12, 23 + (i + 7) % 12) for i in range(12)],
            cuts,
            strict=True,
        ):
            other = copy.deepcopy(rng)
            sr2 = copy.deepcopy(sr)
            plan = list(zip([0, 1, 2, 3, 4, 5, 5, 6, 6], schedule(coin), strict=True))
            left, right = iter(plan), iter(plan)
            run = partial(block, reader=(*reader, left))
            paired = partial(block, reader=(*reader, right))
            picked.append(
                assess(system, rng, u, v, w, cut, params, rate, False, sr, executor=run)
            )
            same.append(
                assess(
                    system,
                    other,
                    u,
                    v,
                    w,
                    cut,
                    params,
                    rate,
                    True,
                    sr2,
                    executor=paired,
                )
            )
            assert rng.bit_generator.state == other.bit_generator.state
            assert next(left, None) is None and next(right, None) is None
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(*(trial(s, r) for s, r in zip(seeds, RATES, strict=True)), strict=True)
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
