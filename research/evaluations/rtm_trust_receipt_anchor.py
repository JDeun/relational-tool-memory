"""R1519–1520. Anchor a relation feature at the moment of verification."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_post as post
import rtm_trust_receipt_post_audit as audit
import rtm_trust_receipt_reciprocal as previous
import torch

PATH = post.panel.root / "rtm-autoresearch-1520-anchor.json.gz"


def anchored(log_odds, step):
    n, t = log_odds.shape
    assert step.shape == (n,) and (step >= 0).all() and (step < t).all()
    live = np.arange(t)[None, :] >= step[:, None]
    difference = log_odds - log_odds[np.arange(n), step, None]
    return np.where(live, np.tanh(difference), 0.0)


def streaming(z, updates):
    # +1 sets the current observation as a new reference. -1 withdraws it.
    last = np.zeros(len(z))
    running = np.zeros(len(z))
    live = np.zeros(len(z), bool)
    out = np.zeros_like(z)
    for t, current in enumerate(z.T):
        instruction = updates[:, t]
        running += np.where(live, current - last, 0.0)
        running[instruction != 0] = 0.0
        live[instruction != 0] = instruction[instruction != 0] > 0
        out[:, t] = np.tanh(running)
        last = current
    return out


def encode(data):
    x, a, info = post.encode(data)
    r = info[-1].numpy()
    odds = np.log(r[..., 1]) - np.log(r[..., 0])
    value = anchored(odds, a[:, 0])
    feature = x.view(2, len(a), 64, 8)
    feature[1, :, :, 6] = torch.as_tensor(value)
    feature[0, :, :, 6] = -feature[1, :, :, 6]
    return x, a, info


def check():
    raw = audit.inputs()
    result = audit.check_prefix(raw, encoder=encode)
    x, a, info = encode(raw)
    original, old, prior = post.encode(raw)
    np.testing.assert_array_equal(a, old)
    for v, w in zip(info, prior, strict=True):
        torch.testing.assert_close(v, w, atol=0, rtol=0)
    keep = [0, 1, 2, 3, 4, 5, 7]
    assert torch.equal(x[:, keep], original[:, keep])
    r = info[-1].numpy()
    z = np.log(r[..., 1]) - np.log(r[..., 0])
    updates = np.zeros_like(z)
    updates[np.arange(len(z)), a[:, 0]] = 1
    delta = np.abs(streaming(z, updates) - anchored(z, a[:, 0]))
    assert delta.max() < 1e-12
    second = np.full(len(z), 40)
    updates = np.zeros_like(z)
    updates[:, 3] = 1
    updates[:, 17] = -1
    updates[:, 40] = 1
    expected = anchored(z, second)
    expected[:, :17] = anchored(z, np.full(len(z), 3))[:, :17]
    np.testing.assert_allclose(streaming(z, updates), expected, atol=1e-12, rtol=0)
    return result | {
        "maxError": float(delta.max()),
        "different": int((x[:, 6] != original[:, 6]).sum()),
    }


def train(path):
    prefix = check()
    print("checked", prefix, flush=True)
    ref = post.b.fresh.read(post.PATH)
    assert post.digest(ref) == previous.LOCK
    doc = post.run(path, encoder=encode)
    for key in ("order", "actions", "bits", "labels", "info"):
        assert doc["train"][key] == ref["train"][key]
    assert doc["actions"] == ref["actions"] and doc["x"] == prefix["x"]
    return doc | {"run": 1520, "parent": previous.LOCK, "prefix": prefix}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.checkpoint:
        assert not PATH.exists()
        doc = train(args.checkpoint)
        post.b.fresh.write(PATH, doc)
        assert post.b.fresh.read(PATH) == doc
        print(post.digest(doc))
    else:
        post.b.decoder.print_report(check())
