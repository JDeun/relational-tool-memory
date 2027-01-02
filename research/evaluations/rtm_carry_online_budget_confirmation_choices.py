"""R5467–5470. Freeze both binary score outcomes before requesting any targets."""

import argparse
import json
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_binding as binding
import rtm_carry_online_budget_confirmation_evidence as evidence
import torch

r = evidence.readout
f, prior = r.f, r.prior
pair, risk, routed = prior.pair, prior.risk, prior.partial.routed
base = pair.prior.base
ROOT = f.ROOT
NAMES = (
    *r.NAMES,
    "gap/interval",
    "gap/matched",
    "gap/other",
    "full/interval",
    "ignore/interval",
)
ARMS = ("Qwen4476", "Gemma4476")


def path(i):
    if i not in range(4):
        raise ValueError("Unknown panel")
    return ROOT / f"rtm-autoresearch-{5467 + i}-confirmation-choices.npz"


def restore():
    selected = r.bounds.read(
        ROOT / "rtm-autoresearch-5384-stream-interval-fit.json", r.LOCK
    )
    learned = r.bounds.read(
        ROOT / "rtm-autoresearch-5373-stream-refit.json", r.prev.matched.LOCK
    )
    assert (
        selected["arms"] == learned["arms"] == ["internal", "common", "direct", "other"]
    )
    interval = [
        r.src.OrderInterval(selected["models"][arm]["point"])
        for arm in selected["arms"]
    ]
    matched = [prior.OrderTrust(np.asarray(s)) for s in learned["moments"][1]]
    np.testing.assert_array_equal(
        [x.rates.numpy() for x in matched], learned["rates"][1]
    )
    assert f.pred.sha(routed.anchor.BASE) == routed.anchor.LOCK
    anchor = routed.anchor.restore(json.loads(routed.anchor.BASE.read_text()))
    x, signals, _, _ = base.old.ctx.train_rows()
    models = base.old.ctx.fit(x, signals, True)
    tables, cuts = pair.calibrate(pair.prior.calibration())
    return interval, matched, anchor, models, tables, cuts


def orientation(models, tables, cuts, writes, reads, indices):
    # R5306 always uses the same calibrated direct correction for both arms.
    scores = base.old.margin.scores(
        models, torch.from_numpy(writes), torch.from_numpy(reads)
    )
    c = base.C, 0
    y = base.margin.enriched(scores[base.C][0], 0.0)[indices]
    out = []
    for k, z in enumerate(scores[base.D]):
        key = base.D, k
        x = base.margin.enriched(z, 0.0)[indices]
        joint = pair.joint(x, y, tables[key], tables[c])
        cut, share, _ = cuts[key][1]
        prob = pair.prior.accept(joint, cut, share)
        move = x[..., 3].astype(int)
        out.append([prior.mass(prob, move, rate) for rate in prior.base.RATES])
    a = np.array(out)
    assert a.shape == (5, 2, 2, 256, 9, 3)
    return a


def forecasts(interval, matched, ctx, anchor, main, other, odds, short):
    tune = prior.corrected
    z, d, _, linear = main.transpose(1, 0, 2)
    inputs = [
        tune(anchor, z),
        anchor,
        tune(anchor, d),
        tune(anchor, np.roll(z, -1, 0)),
        tune(anchor, other),
        tune(anchor, linear),
        tune(anchor, np.roll(z, 1, 0)),
    ]
    # Keep each sham direction separate until after squaring.
    std = [(0, 0), (0, 1), (1, 1), (2, 2), (3, 4), (0, 3), (0, 5)]
    blend = [(0, 0), (0, 1), (2, 2), (3, 4)]

    def read(j, k):
        return interval[j](
            ctx,
            torch.from_numpy(inputs[k]),
            torch.from_numpy(odds),
            torch.from_numpy(short),
        ).numpy()

    def mix(j, k):
        x = matched[j](ctx, torch.from_numpy(inputs[k])).numpy()
        return odds + np.where(short, *r.prev.matched.blend.FIXED) * (x - odds)

    pred = np.stack(
        [*[read(*key) for key in std], *[mix(*key) for key in blend], odds, read(0, 6)],
        1,
    )
    if (
        pred.shape != (3, 13, len(short))
        or not ((pred >= -1e-12) & (pred <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid frozen prediction")
    return pred


def paired(g, w):
    # Last axis follows the twelve R5398 readouts.
    if (
        g.shape[-1] != 12
        or w.shape != (4, g.shape[-2])
        or not ((w >= 0) & (w <= 1)).all()
    ):
        raise ValueError("Unexpected readout or allocation")
    low, high, gap, full = [g * a[:, None] for a in w]
    common = r.combine(np.concatenate((low, high), axis=-1))
    return np.concatenate(
        (common, gap[..., [0, 7, 10]], full[..., :1], high[..., :1]), axis=-1
    )


def accumulate(pred, first, mass, weights, index):
    h, b, q = index
    if (
        mass.shape != (2, len(h), 3)
        or pred.shape != (3, 13, len(h))
        or first.shape != h.shape
    ):
        raise ValueError("Misaligned request paths")
    np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-14, rtol=0)
    if not np.isfinite(pred).all() or (mass < 0).any():
        raise ValueError("Invalid path probability")
    block = np.zeros((2, 256, 64, 26, 2))
    # A binary decision has two possible losses. Average the losses of each
    # actual decision, never the probabilities of mutually exclusive paths.
    for y in (0, 1):
        g = (first - y) ** 2 - (pred - y) ** 2
        g[:, 5] = (g[:, 5] + g[:, 12]) / 2
        avg = np.einsum("unr,rmn->unm", mass, g[:, :12])
        choices = paired(avg, weights[:, h, b])
        for u in range(2):
            for k in range(26):
                block[u, :, :, k, y] = np.bincount(
                    h * 64 + q, weights=choices[u, :, k], minlength=256 * 64
                ).reshape(256, 64)
    return block


def calculate(
    i, doc, values, prob, writes, reads, linear, gemma, weights, logs, params
):
    interval, matched, anchor, *repair = params
    masses = orientation(*repair, writes, reads, doc["indices"][0])
    beta = f.coefficients(i)
    q = reads[:, 1, :, 0]
    signals = np.stack([q, np.zeros_like(q), linear], axis=2)
    sums = np.zeros((2, 2, 2, 256, 64, 26, 2))
    hashes = []
    for t in range(2):
        one = doc["one"][t]
        obs = risk.observations(doc, t, prob[t], values, writes[0])
        h, b, k = ix = obs[0]
        assert (k >= doc["steps"][h, 5] + 2).all()
        ctx = prior.context(torch.from_numpy(obs[3]))
        orders = prior.prev.aligned(obs, writes)
        odds = np.broadcast_to(one[ix] + obs[4], (3, len(h))).copy()
        short = logs[1, t, h, b, k] > 0

        def proposals(g, j, t=t):
            return routed.prior.proposals(doc, t, prob[t], values, beta, reads, g, j)

        other = [a[:, 1, h, b, k] for a in proposals(gemma[0], 0)]
        for j, view in enumerate((signals, gemma[1])):
            count = 0
            for seed, raw in enumerate(proposals(view, 1)):
                a = prior.anchor(
                    orders, obs, anchor[1, seed, 1], reads[:, 1, seed, 1], one
                )
                p = forecasts(
                    interval,
                    matched,
                    ctx,
                    a,
                    raw[:, :, h, b, k],
                    other[seed],
                    odds,
                    short,
                )
                hashes.append(sha256(p.tobytes()).hexdigest())
                sums[t, :, j] += (
                    accumulate(p, one[ix], masses[seed, :, t][:, h, b], weights[t], ix)
                    / 5
                )
                count += 1
            assert count == 5
            print("choices", i, t, j, flush=True)
    assert np.isfinite(sums).all() and not sums[..., 20, :].any()
    return sums, masses, hashes


def sources(i):
    pred = binding.pred
    return [
        pred.inputs.path(i),
        pred.output(i),
        pred.crossed(i),
        binding.export.INPUT,
        binding.export.RESULT,
        evidence.duration.value.path(i),
        evidence.duration.path(i),
        binding.QWEN,
        *binding.INPUTS,
        *binding.RESULTS,
        evidence.path(i),
        r.fit.DEST,
        routed.anchor.BASE,
        f.WEIGHTS,
        f.BOUNDARIES,
        ROOT / "rtm-autoresearch-5384-stream-interval-fit.json",
        ROOT / "rtm-autoresearch-5373-stream-refit.json",
    ]


def inputs(i, baseline):
    d, doc, cross, _ = binding.export.load(i)
    raw = f.raw.combine(d, doc, cross, baseline)
    with patch.object(f, "value", evidence.duration.value):
        prob, _ = f.inputs(i, raw)
    with np.load(binding.QWEN) as q:
        reads = binding.validate(i, q)
        writes = q[f"writes{i}"]
    with np.load(evidence.path(i)) as z:
        assert str(z["registration"]) == evidence.duration.value.REG
        assert int(z["run"]) == 5463 + i and int(z["seed"]) == evidence.SEEDS[i]
        assert tuple(z["groups"]) == evidence.GROUPS and z["errors"].max() < 1e-10
        paths = sources(i)
        assert list(z["sources"]) == [f.pred.sha(paths[k]) for k in (0, 1, 6, 13)]
        weights = evidence.allocate(
            z["probability"], d["steps"][:, 5], evidence.SEEDS[i]
        )
        np.testing.assert_array_equal(weights, z["weights"])
        logs = z["logRatio"]
    return raw, evidence.duration.verify(i), prob, writes, reads, weights, logs


@torch.no_grad()
def run(indices):
    params = restore()
    gemma = binding.verify()
    baseline, _ = binding.export.verify()
    with patch.object(risk.transfer, "QWEN", binding.QWEN):
        linear = routed.linear.inputs()
    for i in indices:
        dest = path(i)
        if dest.exists():
            raise FileExistsError(dest)
        files = sources(i)
        locks = [f.pred.sha(x) for x in files]
        doc, values, prob, writes, reads, weights, logs = inputs(i, baseline[i])
        sums, mass, hashes = calculate(
            i,
            doc,
            values,
            prob,
            writes,
            reads,
            linear[i, 1],
            [a[i] for a in gemma],
            weights,
            logs,
            params,
        )
        assert locks == [f.pred.sha(x) for x in files]
        with dest.open("xb") as out:
            np.savez_compressed(
                out,
                run=5467 + i,
                registration=evidence.duration.value.REG,
                files=[x.name for x in files],
                sources=locks,
                methods=NAMES,
                arms=ARMS,
                rates=prior.base.RATES,
                schedules=f.SCHEDULES,
                conditional=sums,
                mass=mass,
                forecasts=hashes,
            )
        print(dest.name, f.pred.sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("panels", type=int, nargs="+", choices=range(4))
    torch.set_num_threads(1)
    run(parser.parse_args().panels)
