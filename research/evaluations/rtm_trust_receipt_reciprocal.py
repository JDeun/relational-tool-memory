"""R1516–17. A shared multiplicative write before the two memory tokens are read."""

import argparse
from pathlib import Path
from time import perf_counter

import rtm_trust_receipt_post as post
import rtm_trust_receipt_post_audit as audit
import torch

query, b, digest = post.query, post.b, post.digest
PATH = post.panel.root / "rtm-autoresearch-1517-reciprocal.json.gz"
LOCK = "7b41126920b98628181cebc8d1b6d8577028c501912112859e99c692c1092c21"
TRAIN = ("rtm", "permuted", "tangent", "direct")
FROZEN = ("episode", "relation", "same", "separate")


def couple(m, key):
    assert m.shape[-2:] == (2, 8) and key in TRAIN + FROZEN
    if key == "separate":
        return m
    if key in ("episode", "relation"):
        m = m * m.new_tensor([key == "episode", key == "relation"])[None, :, None]
    return m * (1 + m.flip(1))


def read(net, cache, x, j, w, key):
    idx = torch.cat([j, j + post.fit.N])
    mem = couple(query.write.writes(x[idx], w), key)
    if key == "direct":
        s = mem.sum((1, 2)) / 4
    else:
        permuted = key == "permuted"
        q, ref, g, scale = (
            a[idx] for a in cache["query_permuted" if permuted else query.PRIMARY]
        )
        if key in ("tangent", "same"):
            s = (g * mem).sum((1, 2)) / scale
        else:
            s = (net.read(q, mem, permuted) - ref) / scale
    return torch.stack(s.chunk(2), 1)


@torch.no_grad()
def infer(net, cache, x, learned, info, action):
    out = {}
    times = {}
    weight = torch.tensor(learned["rtm"]["matrix"])
    for k in TRAIN + FROZEN:
        w = torch.tensor(learned[k]["matrix"]) if k in learned else weight
        start = perf_counter()
        s = torch.cat(
            [read(net, cache, x, j, w, k) for j in torch.arange(post.fit.N).split(128)]
        )
        times[k] = perf_counter() - start
        out[k] = s.double().reshape(256, 64, 2)
        print("read", k, times[k], flush=True)
    span = info[1].diff(dim=2).abs().squeeze(-1)
    at = torch.maximum(span.argmax(1), torch.tensor(action[:, 0]))
    ids = torch.arange(256) * 64 + at
    both = torch.cat([ids, ids + post.fit.N])
    q, ref, _, scale = (a[both] for a in cache[query.PRIMARY])
    h = x[both]
    mem = couple(query.write.writes(h, weight), "rtm")
    checks = []
    for side in range(2):
        j = torch.arange(0, 256, 8) + 256 * side
        z = net.full(q[j], torch.zeros_like(mem[j]))
        v = (net.full(q[j], mem[j]) - z) / scale[j]
        source = out["rtm"].reshape(-1, 2)[ids[::8], side]
        error = float((source - v).abs().max())
        assert error < 1e-5 and (z - ref[j]).abs().max() <= 1e-8
        checks.append({"sites": ids[::8].tolist(), "full": v.tolist(), "error": error})
    p, d, r = (v[torch.arange(256), at] for v in info)
    expected = out["rtm"].reshape(-1, 2)[ids]

    def replay(m, q=q, ref=ref, scale=scale):
        return torch.stack(((net.read(q, m) - ref) / scale).chunk(2), 1)

    first = replay(mem)
    fixed = replay(mem.roll(256, 0), q.roll(256, 0), ref.roll(256), scale.roll(256))
    mem.zero_()
    empty = replay(mem)
    mem.copy_(couple(query.write.writes(h, weight), "rtm"))
    restored = replay(mem)
    target = post.predict((p, d, r), expected)
    tests = {
        "first": float((first - expected).abs().max()),
        "corrected": float(
            (post.predict((p, d.flip(1), r.flip(1)), fixed) - target.flip(1))
            .abs()
            .max()
        ),
        "removed": float(empty.abs().max()),
        "withdraw": float(
            (post.predict((p, torch.zeros_like(d), r), empty) - p[:, None]).abs().max()
        ),
        "restore": float((post.predict((p, d, r), restored) - target).abs().max()),
    }
    assert max(tests.values()) <= 1e-6
    return {
        "signals": {k: s.tolist() for k, s in out.items()},
        "times": times,
        "hooks": checks,
        "checks": tests,
    }


def run(path):
    prior = b.fresh.read(post.PATH)
    assert (
        digest(prior) == LOCK
        and prior["revision"] == post.fit.fit.qwen.checkpoint.REVISION
    )
    train = post.training()
    x, a, info, bit, y, order = train
    assert prior["train"] == {
        "x": digest(x.tolist()),
        "actions": digest(a.tolist()),
        "bits": digest(bit.tolist()),
        "labels": digest(y.tolist()),
        "order": order.tolist(),
        "info": [digest(v.tolist()) for v in info],
    }
    net = query.write.Query(path)
    before = net.net.ordinary()
    cache, prep = query.prepare(net, x)
    learned = {key: post.learn(net, cache, train, key, reader=read) for key in TRAIN}
    for v in learned.values():
        assert abs(v["trace"][0][2] - prior["learned"]["rtm"]["trace"][0][2]) < 1e-12
    hx, ha, hi = post.encode(audit.inputs())
    assert digest(hx.tolist()) == prior["x"] and ha.tolist() == prior["actions"]
    hc, hprep = query.prepare(net, hx)
    out = infer(net, hc, hx, learned, hi, ha)
    assert torch.equal(before, net.net.ordinary()) and list(before.shape) == [6, 248320]
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    return {
        "run": 1517,
        "parent": LOCK,
        "revision": prior["revision"],
        "learned": learned,
        "ordinary": 0,
        "prepare": [prep, hprep],
        **out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    assert not PATH.exists()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    doc = run(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc))
