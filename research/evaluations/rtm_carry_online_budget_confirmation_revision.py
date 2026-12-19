"""R5489. Replace only the R4476 correction read and replay fixed R5374 mixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_choices as m
import rtm_carry_online_budget_confirmation_refresh as refresh
import rtm_carry_online_budget_confirmation_side as side
import torch

from research.runtime.rtm_masked_phase_trust import MaskedPhaseTrust

source = refresh.source
cache = side.cache
DEST = source.ROOT / "rtm-autoresearch-5489-confirmation-revision.json"
METHODS = tuple(
    f"{k}/{name}" for k in ("internal", "direct") for name in source.MODES
) + ("off", "direct2")


def setup():
    old = m.r.bounds.read(
        source.ROOT / "rtm-autoresearch-5373-stream-refit.json", m.r.prev.matched.LOCK
    )
    matched = [m.prior.OrderTrust(np.asarray(a)) for a in old["moments"][1]]
    np.testing.assert_array_equal([a.rates.numpy() for a in matched], old["rates"][1])
    anchor = m.routed.anchor
    assert source.sha(anchor.BASE) == anchor.LOCK
    return matched, anchor.restore(json.loads(anchor.BASE.read_text()))


def inputs(i, z, refs):
    with (
        source.read(f"{5233 + i}-replication-inputs") as d,
        source.read(f"{5241 + i}-variance-scores") as doc,
        source.read(f"{5237 + i}-variance-cross") as cf,
        source.read(f"{5251 + i}-variance-duration") as duration,
    ):
        cross = cf["cross"]
        raw = {
            "steps": d["steps"],
            "flips": d["flips"],
            "one": doc["one"],
            "two": doc["pairs"][..., 5, :],
            "ab": cross[0],
            "ba": cross[1],
            "indices": source.indices(doc),
        }
        np.testing.assert_array_equal(raw["indices"], z[f"original{i}"])
        np.testing.assert_array_equal(raw["steps"], z[f"steps{i}"])
        prob, _ = m.f.inputs(i, raw)
        return (
            raw,
            prob,
            duration["values"],
            refs[f"writes{i}"],
            refs[f"panel{i}"][:, 1, :, 1],
            m.f.coefficients(i),
        )


def select(obs, index):
    shape = (256, 9, 64)
    old = np.ravel_multi_index(obs[0], shape)
    keys = np.ravel_multi_index(index, shape)
    idx = np.searchsorted(old, keys)
    np.testing.assert_array_equal(old[idx], keys)
    return (tuple(index), *(a[idx] for a in obs[1:]))


def prepare(doc, t, obs, index):
    (h, b, k), _, _, shared, delta, fixed = obs
    p = shared[:, 8]
    before, now = shared[:, 6:8].T
    fast = np.clip(p + shared[:, 10], 0, 1)
    q, ba, ab = [doc[key][t, h, b, k] for key in ("two", "ba", "ab")]
    odds = p + delta
    diff = np.column_stack((fast, ba, ab, fixed, odds)) - p[:, None]
    phase = shared[:, 1:4].argmax(1)
    fresh = phase == 2
    agree = ((q > p) & (fast > p)) | ((q < p) & (fast < p))
    common = np.column_stack(
        (
            np.ones(len(k)),
            shared[:, 5],
            phase > 0,
            fresh,
            agree,
            2 * now - 1,
            now - before,
            shared[:, 4],
        )
    )
    first = index[0, t, h, b]
    current = index[fresh.astype(int), t, h, b]
    np.testing.assert_array_equal(first[~fresh], current[~fresh])
    return torch.from_numpy(common), first, current, diff, odds


def forecast(parameters, seed, signals, bundle, p):
    _, cuts, logits = parameters
    common, first, current, diff, _ = bundle
    gate = MaskedPhaseTrust(cuts[:, seed], mask=6)
    gate.logits.copy_(logits)
    assert signals.shape[:2] == (5, 3)
    x = np.tanh(signals)
    # Signals vary by write and order. Compute all table lookups on the same observed rows.
    out = np.empty((5, 3, len(first)))
    for a, s in np.ndindex(5, 3):
        initial, active = [torch.from_numpy(x[a, s, ix]) for ix in (first, current)]
        prob = gate.probabilities(common, initial, active).numpy()
        out[a, s] = p + (prob[:, 1:] * diff).sum(-1)
    return out


def blend(model, ctx, anchor, raw, odds, short):
    corrected = anchor if raw is None else m.prior.corrected(anchor, raw)
    x = model(ctx, torch.from_numpy(corrected)).numpy()
    return odds + np.where(short, *m.r.prev.matched.blend.FIXED) * (x - odds)


def evaluate(t, panel, d, labels, index, score, params):
    doc, prob, values, writes, ref, beta = panel
    matched, models = params
    all_obs = m.risk.observations(doc, t, prob[t], values, writes[0])
    obs = select(all_obs, d["index"])
    np.testing.assert_array_equal(d["first"], obs[3][:, 8])
    bundle = prepare(doc, t, obs, index)
    odds = np.broadcast_to(bundle[-1], (3, len(d["first"])))
    ctx = m.prior.context(torch.from_numpy(obs[3]))
    orders = m.prior.prev.aligned(obs, writes)
    h, _, k = obs[0]
    sel = side.groups(d, labels)
    total = np.zeros((2, 20, len(METHODS)))
    audit = np.zeros(3)
    p = d["first"]
    y = labels["y"][h, k].astype(float)
    counts = np.zeros((len(METHODS), 2))
    for seed in range(5):
        anchor = m.prior.anchor(
            orders, obs, models[1, seed, 1], ref[:, seed], doc["one"][t]
        )
        short = d["log"] > 0
        pred = []
        for j, (mode, net) in enumerate([("internal", 0), ("direct", 2)]):
            raw = forecast(
                beta[m.risk.repair.MODELS[1], mode],
                seed,
                score[:, :, seed, j],
                bundle,
                p,
            )
            pred.extend(blend(matched[net], ctx, anchor, a, odds, short) for a in raw)
        pred.append(blend(matched[0], ctx, anchor, None, odds, short))
        pred.append(d["pred"][0, seed, :, 2])
        q = np.stack(pred)
        if not np.isfinite(q).all() or q.min() < -1e-12 or q.max() > 1 + 1e-12:
            raise ValueError("Invalid forecast")
        expected = d["pred"][0, seed].transpose(1, 0, 2)
        audit = np.maximum(audit, abs(q[[0, 10, 11]] - expected).max((1, 2)))
        w = d["mass"][seed].transpose(0, 2, 1) * (d["weight"] / 5)
        gain = (q - p) * (2 * y - p - q)
        total += sel @ np.einsum("umn,lmn->unl", w, gain)
        controls = np.repeat(q[[0, 5, 10]], (5, 5, 2), axis=0)
        counts[:, 0] += np.einsum("umn,lmn->l", w, abs(q - controls) > 1e-12)
        counts[:, 1] += w.sum()
    return total, audit, counts


@torch.no_grad()
def report(root):
    assert (
        source.sha(source.DEST) == refresh.LOCK
        and source.sha(source.REFERENCE) == source.LOCK
    )
    meta, _, base, labs, load = side.dataset(root)
    totals = np.zeros((4, 2, 2, 20, len(METHODS)))
    audit = np.zeros(3)
    counts = np.zeros((len(METHODS), 2))
    rates = np.zeros(3)
    params = setup()
    with (
        np.load(source.DEST) as z,
        np.load(source.REFERENCE) as refs,
        np.load(refresh.DEST) as v,
    ):
        assert str(v["source"]) == refresh.LOCK and list(v["modes"]) == list(
            source.MODES
        )
        assert tuple(v["kinds"]) == refresh.KINDS
        np.testing.assert_array_equal(v["ordinary"], [6, 0])
        np.testing.assert_array_equal(v["weights"], refresh.pred.locks()[1])
        for i in range(4):
            panel = inputs(i, z, refs)
            score = v[f"scores{i}"]
            assert v[f"audit{i}"].max() < 1e-8 and abs(score[:, :, :, 2]).max() < 1e-10
            for t in range(2):
                d = load(i, t)
                totals[i, t], check, changed = evaluate(
                    t, panel, d, labs[i], z[f"index{i}"], score, params
                )
                audit = np.maximum(audit, check)
                counts += changed
                h, b, _k = d["index"]
                active = d["lag"] == 0
                g = z[f"gate{i}"][0, t, h[active], b[active]]
                w = d["weight"][active]
                rates += [w.sum(), w @ g, w @ (g >= 0.5)]
                print(i, t, audit, flush=True)
    blocks = totals[..., :8, :].reshape(4, 2, 2, 2, 4, -1).transpose(
        0, 3, 1, 2, 4, 5
    ) / (32 * 64)
    den = np.asarray(base["counts"])
    guards = (
        totals[..., 8:, :].sum(0).reshape(2, 2, 2, 6, -1).transpose(2, 0, 1, 3, 4)
        / den[:, None, None, :, None]
    )
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    means = blocks.mean((0, 1, 2, 3, 4))
    errors = {}
    for name, new in [("blocks", blocks), ("guards", guards)]:
        old = np.take(np.asarray(base[name]), 0, axis=4 if name == "blocks" else 3)[
            ..., 4
        ]
        errors[name] = float(abs(new[..., [0, 10, 11]] - old).max())
    assert max(errors.values()) < 1e-12 and audit.max() < 1e-8, (errors, audit)
    checks = [0, 2, 3, 4, 6, 11, 10]
    diff = means[1] - np.r_[means[checks], meta["target"]]
    return {
        "run": 5489,
        "registration": source.REG,
        "source": "R5264 reused",
        "backbone": "Qwen4476",
        "reads": source.sha(refresh.DEST),
        "paths": source.sha(cache.DEST),
        "modes": METHODS,
        "windows": meta["windows"],
        "means": means.tolist(),
        "byEnvironment": blocks.mean((0, 2, 3, 4)).tolist(),
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "harm": harm.tolist(),
        "errors": errors,
        "audit": audit.tolist(),
        "arrival": [float(rates[0]), *(rates[1:] / rates[0]).tolist()],
        "changeFraction": (counts[:10, 0] / counts[:10, 1]).tolist(),
        "axes": {
            "blocks": "panel environment schedule error family mode",
            "guards": "environment schedule error window mode",
            "arrival": "allocatedWeight meanGate shareAtLeastHalf",
            "changeFraction": "first ten modes vs respective original",
        },
        "vs": [*[METHODS[k] for k in checks], "target"],
        "difference": diff.tolist(),
        "pass": bool((diff > 0).all() and not harm[1]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    doc = report(args.root)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
