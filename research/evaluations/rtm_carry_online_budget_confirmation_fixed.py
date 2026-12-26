"""R5501. Apply the four-fold mean parameters without loading any new targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_past as prev
import rtm_carry_online_budget_confirmation_transfer as transfer
import torch

base, source, m = prev.prev, prev.source, transfer.m
REG = transfer.REG
LOCK = "4313439b3fe53bfd2180e380ed497fc255aff6664315d003047d08756ca01866"
OUTPUT = "rtm-autoresearch-5501-confirmation-fixed.npz"
N = len(base.NAMES)


def allocation(i, steps):
    with np.load(transfer.verify(m.evidence.path(i))) as z:
        prob = z["probability"]
        log = z["logRatio"][0, ..., 63]
        weights = z["weights"]
    model = m.r.fit
    with np.load(transfer.verify(model.DEST)) as z:
        fit = prev.CheckValue(z["coefficients"])
    order, b = model.routes.fb.stream.paths(m.evidence.SEEDS[i])
    h = order + np.arange(8)[:, None, None] * 32
    v = torch.from_numpy(prob[:, :, h, b])
    a = fit(
        *v, torch.from_numpy(62 - steps[h, 5].astype(float)).expand_as(v[0])
    ).numpy()
    w = model.routes.fb.pairs.allocation(a[..., 4])
    for t in range(2):
        rates = prev.past(log[t, h, b])
        stats = prev.compress(w[t], h, b, rates)
        np.testing.assert_array_equal(stats[0], weights[t, 0] + weights[t, 1])
        yield stats


def fixed(i, t, data, params, gemma, mass):
    doc, values, prob, writes, reads, weights, logs = data
    matched, anchor = params
    obs = m.risk.observations(doc, t, prob[t], values, writes[0])
    h, b, k = ix = obs[0]
    one = doc["one"][t]
    ctx = m.prior.context(torch.from_numpy(obs[3]))
    orders = m.prior.prev.aligned(obs, writes)
    odds = np.broadcast_to(one[ix] + obs[4], (3, len(h))).copy()
    short = logs[1, t, h, b, k] > 0
    proposals = m.routed.prior.proposals(
        doc, t, prob[t], values, m.f.coefficients(i), reads, gemma, 0
    )
    q = []
    for seed, raw in enumerate(proposals):
        a = m.prior.anchor(orders, obs, anchor[1, seed, 1], reads[:, 1, seed, 1], one)
        q.append(base.src.blend(matched[3], ctx, a, raw[:, 1, h, b, k], odds, short))
    wt = weights[t, 0, h, b] + weights[t, 1, h, b]
    use = wt > 0
    pred = np.zeros((1, 5, 3, 3, use.sum()))
    pred[0, :, :, 2] = np.stack(q)[..., use]
    return {
        "index": np.stack(ix)[:, use],
        "pred": pred,
        "mass": mass[:, :, t][:, :, h[use], b[use]],
        "first": one[ix][use],
        "lag": (k - doc["steps"][h, 5] - 2)[use],
        "weight": wt[use],
        "log": logs[1, t, h, b, k][use],
    }


def conditional(d, streams, heads, stats):
    h, b, k = d["index"]
    code = h * 64 + k
    w, a, c = stats
    np.testing.assert_array_equal(w[h, b], d["weight"])
    alpha = np.stack(
        (np.ones_like(a[:, h, b]), a[:, h, b] / w[h, b], c[:, h, b] / w[h, b]), axis=-1
    )
    out = np.zeros((2, 256 * 64, N, 8, 2))
    for _, j, x, q, weight in streams:
        r = heads[j](torch.from_numpy(q), x).numpy()[..., 2]
        for y in (0, 1):
            poly = prev.coefficients(d["first"], y, q, r)
            sums = np.einsum("urn,rnc->unc", weight, poly)
            gains = np.einsum("unc,pnc->upn", sums, alpha)
            for u, l in np.ndindex(2, 8):
                out[u, :, j, l, y] += np.bincount(code, gains[u, l], minlength=256 * 64)
    return out.reshape(2, 256, 64, N, 8, 2)


@torch.no_grad()
def run(dest):
    path = dest / OUTPUT
    if path.exists():
        raise FileExistsError(path)
    files = [
        dest / k
        for k in (transfer.INPUT, transfer.OUTPUT, base.DEST.name, prev.DEST.name)
    ]
    hashes = [source.sha(x) for x in files]
    assert hashes[2:] == [prev.LOCK, LOCK]
    old = json.loads(files[2].read_text())
    heads = [
        base.PairedRevision(torch.from_numpy(np.mean(x, axis=0))) for x in old["beta"]
    ]
    params = base.src.setup()
    gemma = m.binding.verify()
    baseline, _ = m.binding.export.verify()
    results = {
        "sources": hashes,
        "registration": REG,
        "seal": transfer.SEAL,
        "names": base.NAMES,
        "policies": prev.POLICIES,
    }
    with np.load(files[0]) as z, np.load(files[1]) as f:
        assert (
            str(f["source"]) == hashes[0]
            and str(z["registration"]) == str(f["registration"]) == REG
        )
        for i in range(4):
            for file in m.sources(i):
                transfer.verify(file)
            data = m.inputs(i, baseline[i])
            steps = data[0]["steps"]
            np.testing.assert_array_equal(steps, z[f"steps{i}"])
            with np.load(transfer.verify(m.path(i))) as pack:
                mass = pack["mass"]
                check = pack["conditional"][:, :, 0, :, :, 18]
            out = []
            for t, stats in enumerate(allocation(i, steps)):
                d = fixed(i, t, data, params, gemma[0][i], mass)
                context = base.prev.current(z[f"index{i}"], z[f"gate{i}"], steps, t, d)
                streams = base.inputs(
                    d, data[1], t, context, f[f"scores{i}"], z[f"table{i}"]
                )
                out.append(conditional(d, streams, heads, stats))
            arr = np.stack(out)
            err = np.abs(arr[..., 4, :] - check[..., None, :]).max()
            assert err < 1e-12 and np.isfinite(arr).all()
            results[f"conditional{i}"] = arr
            results[f"audit{i}"] = err
            print(i, err, flush=True)
    with path.open("xb") as fp:
        np.savez_compressed(fp, **results)
    print(source.sha(path))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=source.ROOT)
    torch.set_num_threads(1)
    run(ap.parse_args().dest)
