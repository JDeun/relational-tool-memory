"""R1512. Prefix, counterfactual answer, and final-block rewrite audit without labels."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_post as post
import torch


def inputs():
    data = post.b.fresh.read(post.panel.DATA)
    state = post.panel.flatten(data["entries"])
    return {k: state[k] for k in ("mass", "forecast", "z")}


def check_prefix(state, encoder=post.encode):
    x, a, info = encoder(state)
    active = np.arange(64)[None] >= a[:, 0, None]
    vec = x.numpy().reshape(2, 256, 64, 8)
    assert np.all(vec[:, ~active] == 0)
    assert np.all(vec[:, active, 0] == 1)
    np.testing.assert_allclose(
        vec[0, ..., 1][active], -vec[1, ..., 1][active], atol=1e-7, rtol=0
    )
    np.testing.assert_array_equal(vec[0, ..., 2], vec[1, ..., 3])
    np.testing.assert_array_equal(vec[0, ..., 4], -vec[1, ..., 4])
    np.testing.assert_array_equal(vec[0, ..., 6], -vec[1, ..., 6])
    cuts = [1, 4, 16, 32, 48, 63]
    for t in cuts:
        changed = {k: v.copy() for k, v in state.items()}
        for key in ("mass", "forecast"):
            v = changed[key].reshape(256, 64, 4)
            v[:, t:] = v[:, t:, ::-1].copy()
            changed[key] = v
        x2, a2, info2 = encoder(changed)
        done = a[:, 0] < t
        np.testing.assert_array_equal(done, a2[:, 0] < t)
        np.testing.assert_array_equal(a[done], a2[done])
        np.testing.assert_array_equal(
            vec[:, :, :t], x2.numpy().reshape(vec.shape)[:, :, :t]
        )
        for i, (v1, v2) in enumerate(zip(info, info2, strict=True)):
            if i != 2:
                np.testing.assert_array_equal(v1[:, :t], v2[:, :t])
            else:
                # The unselected record's r is not available to the learner.
                np.testing.assert_array_equal(v1[done, :t], v2[done, :t])
    return {
        "cuts": cuts,
        "active": int(active.sum()),
        "actions": post.digest(a.tolist()),
        "x": post.digest(x.tolist()),
        "inputs": post.digest({k: v.tolist() for k, v in state.items()}),
    }


def rewrite(path, state, lock, encoder=post.encode, source=post.PATH):
    doc = post.b.fresh.read(source)
    assert post.digest(doc) == lock
    x, a, info = encoder(state)
    assert doc["x"] == post.digest(x.tolist()) and doc["actions"] == a.tolist()
    net = post.query.write.Query(path)
    mat = torch.tensor(doc["learned"]["rtm"]["matrix"])
    # One site per history with greatest separation after the chosen check.
    sites = torch.tensor(a[:, 0])
    r = torch.arange(256)
    span = info[1].diff(dim=2).squeeze(-1).abs()
    sites = torch.maximum(span.argmax(1), sites)
    flat = r * 64 + sites
    ref = torch.tensor(doc["signals"]["rtm"], dtype=torch.double)[r, sites]
    prior, delta, mass = (v[r, sites] for v in info)
    data = (prior, delta, mass)
    target = post.predict(data, ref)
    no_write = post.predict(data, torch.zeros_like(ref))
    checks = {}

    def record(key, actual, wanted):
        err = float((actual - wanted).abs().max())
        assert err <= 1e-5
        checks[key] = err

    u = flat
    both = torch.cat((u, u + post.fit.N))
    features = x[both]
    q = features[:, post.query.write.QUERY]
    base, _, scale = net.reference(q)
    with torch.no_grad():
        mem = features.new_zeros((len(q), 2, 8), dtype=torch.double)
        saved = post.query.write.writes(features, mat)

        def read(q, mem, base, scale):
            out = (net.read(q, mem) - base) / scale
            return torch.stack(out.chunk(2), dim=-1)

        mem.copy_(saved)
        first = read(q, mem, base, scale)
        record("fullSignal", first, ref)
        record("first", post.predict(data, first), target)
        mem.copy_(saved.roll(len(flat), 0))
        reversed_sig = read(
            q.roll(len(flat), 0), mem, base.roll(len(flat)), scale.roll(len(flat))
        )
        record(
            "corrected",
            post.predict((prior, delta.flip(1), mass.flip(1)), reversed_sig),
            target.flip(1),
        )
        mem.zero_()
        zero = read(q, mem, base, scale)
        record("noWrite", post.predict(data, zero), no_write)
        q0 = torch.zeros_like(q)
        blank = net.read(q0, mem)
        withdrawn = read(q0, mem, blank, scale)
        record(
            "withdraw",
            post.predict((prior, torch.zeros_like(delta), mass), withdrawn),
            prior[:, None].expand_as(target),
        )
        mem.copy_(post.query.write.writes(features, mat))
        restored = read(q, mem, base, scale)
        record("restored", post.predict(data, restored), target)
        record("repeat", restored, first)
    return {
        "lock": lock,
        "sites": sites.tolist(),
        "checks": checks,
        "nonzero": int((span.max(1).values > 0).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--lock")
    args = p.parse_args()
    torch.set_num_threads(4)
    state = inputs()
    result = check_prefix(state)
    if args.checkpoint:
        result["rewrite"] = rewrite(args.checkpoint, state, args.lock)
    post.b.decoder.print_report(result)
