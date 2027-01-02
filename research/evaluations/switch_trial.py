"""Blind natural prediction followed by a fixed, label-free interchange."""

import json
import sys
import zlib

import numpy as np
import torch
from switch_axes import axes, joint, patch, random_axes
from switch_corpus import catalogue, manifests
from switch_episodes import SEEDS, build, choose, receipts
from switch_qwen import make
from torch import nn
from torch.nn import functional as F


def native(a):
    if isinstance(a, np.ndarray):
        return a.tolist()
    if isinstance(a, np.generic):
        return a.item()
    if isinstance(a, torch.Tensor):
        return a.detach().tolist()
    raise TypeError(type(a))


def inputs(x):
    return torch.asinh(
        torch.tensor(x, dtype=torch.float32) / torch.tensor([8.0, 3.0, 16.0])
    ).reshape(-1, 6)


def read(reader, z, q, late=False):
    code = z.repeat_interleave(2, dim=0)
    idx = q.flatten()
    if late:
        return (reader.prior[idx] + 2 * code.gather(1, idx[:, None])[:, 0]).view(-1, 2)
    return reader.logits(code, idx).reshape(-1, 2)


def fit(reader, train, seed, late):
    x, t, _, q, _ = train
    a = inputs(x)
    target = torch.tensor(t, dtype=torch.float32).reshape(-1, 2)
    query = torch.tensor(q).repeat_interleave(4, dim=0)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 8))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.023)
    curve = []
    for _ in range(6):
        total = 0
        for ix in torch.randperm(len(a)).split(64):
            optimizer.zero_grad(set_to_none=True)
            z = net(a[ix])
            m = read(reader, z, query[ix], late)
            loss = (
                F.binary_cross_entropy_with_logits(m, target[ix])
                + 0.0005 * z.square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            total += loss.item() * len(ix)
        curve.append(total / len(a))
    net.requires_grad_(False).eval()
    return net, {"loss": curve, "parameters": net.state_dict()}


@torch.no_grad()
def decode(r, z, q, late=False, hook=False):
    code = torch.as_tensor(np.ascontiguousarray(z), dtype=torch.float32).reshape(-1, 8)
    query = torch.as_tensor(np.ascontiguousarray(q), dtype=torch.int64).reshape(-1, 2)
    assert len(code) == len(query)
    out = []
    for p in range(0, len(code), 32 if hook else 128):
        sl = slice(p, p + (32 if hook else 128))
        if hook:
            m = r.hook(code[sl].repeat_interleave(2, dim=0), query[sl].flatten()).view(
                -1, 2
            )
        else:
            m = read(r, code[sl], query[sl], late)
        out.append(m)
    return torch.cat(out).numpy().reshape(*q.shape)


def encode(net, x):
    return net(inputs(x)).numpy().astype(np.float64).reshape(*x.shape[:-2], 8)


def exchanges(base, directions, rand, q, reader, late):
    n = len(base)
    idx, c, _alt, donor = choose(n)
    h = base[idx, c]
    src = base[donor, 3 - c]
    same = base[donor, c]
    both = joint(h, src, directions)
    out = {"both": decode(reader, both, q, late), "copy": decode(reader, src, q, late)}
    modes = {}
    for i in (0, 1):
        u = directions[i]
        v = rand[i]
        delta = (src - h) @ u
        values = {
            "swap": patch(h, src, u),
            "other": patch(h, src, directions[1 - i]),
            "random": patch(h, src, v),
            "matched": h + delta[:, None] * v,
            "placebo": patch(h, same, u),
            "erase": patch(h, np.zeros_like(h), u),
        }
        for key, val in values.items():
            modes.setdefault(key, []).append(val)
        recovered = patch(values["swap"], h, u)
        assert np.max(np.abs(recovered - h)) < 1e-10
    query = np.repeat(q[:, None, :], 2, axis=1)
    for key, values in modes.items():
        zs = np.stack(values, axis=1)
        out[key] = decode(reader, zs, query, late)
        if key == "swap" and not late:
            out["hook"] = decode(reader, zs, query, hook=True)
    return out


def audit(reader, net, x, z, q):
    idx, c, alt, _ = choose(len(x))
    wrong = x[idx, c].copy()
    wrong[:, 0, 2] = x[idx, alt[:, 0], 0, 2]
    corrected = wrong.copy()
    corrected[:, 0, 2] = x[idx, c, 0, 2]
    assert np.array_equal(corrected, x[idx, c])
    wr = encode(net, wrong)
    right = encode(net, corrected)
    # Repeating from unchanged receipts isolates revision from update order.
    output = [
        decode(reader, code, q)
        for code in (wr, right, encode(net, wrong), encode(net, corrected))
    ]
    assert np.array_equal(output[0], output[2]) and np.array_equal(output[1], output[3])
    assert np.array_equal(wr, encode(net, wrong)) and np.array_equal(
        right, encode(net, corrected)
    )
    assert np.allclose(right, z[idx, c], atol=1e-5)
    return {
        "wrong": output[0],
        "correct": output[1],
        "altered": (wrong[:, 0, 2] != corrected[:, 0, 2]),
    }


def study(reader, train, test, seed):
    x, _, _, q, _ = test
    allq = np.repeat(q[:, None, :], 4, axis=1)
    out = {}
    for late in (False, True):
        net, checkpoint = fit(reader, train, seed + 1, late)
        ref = encode(net, train[0]).reshape(-1, 2, 2, 8)
        u = axes(ref)
        rnd = random_axes(u, seed + 2)
        z = encode(net, x)
        report = {
            "state": checkpoint,
            "axes": u,
            "random_axes": rnd,
            "memory": z,
            "natural": decode(reader, z, allq, late),
            "exchange": exchanges(z, u, rnd, q, reader, late),
        }
        if not late:
            report["hook"] = decode(reader, z, allq, hook=True)
            report["base"] = decode(reader, np.zeros_like(z), allq)
            report["negated"] = decode(reader, -z, allq)
            for key, j in (("no_old", 0), ("no_probe", 2)):
                changed = x.copy()
                changed[..., j] = 0
                report[key] = decode(reader, encode(net, changed), allq)
            report["audit"] = audit(reader, net, x, z, q)
        out["late" if late else "inside"] = report
    out["direct"] = receipts(train, test)
    return out


def main(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    reader = make(tag)
    blocks = catalogue()
    out = {
        "reader": reader.info,
        "corpus": manifests(),
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
    }
    for letter, held in (("a", "c"), ("b", "d")):
        seed = SEEDS[letter]
        rng = np.random.default_rng(seed)
        train = build(rng, blocks[letter], 96)
        test = build(rng, blocks[held], 80)
        out[letter] = {
            "train": train[-1],
            "held": test[-1],
            "results": study(reader, train, test, seed),
        }
    print(json.dumps(out, default=native, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1])
