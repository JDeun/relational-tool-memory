"""R6350/51. Learn an intervention from two questions about one report."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_dual_capture as source
import torch
from rtm_prefix_locks import PINS
from rtm_repair_midpoint_run import center
from rtm_repair_offset_run import bounded, build, cap, fit, io, live, old, signed, write

SEEDS = (634702, 634703)
ARMS = ("dual", "midpoint", "episode", "relation", "noContrast")


def paired(a, v, dev):
    read, focus, sign = build(a, v, dev)
    alternate = dict(v)
    rows = np.arange(384).reshape(96, 2, 2) if dev else None
    for k in old.FIELDS:
        h = v[k].copy()
        if dev:
            h[rows[:, 0]] = h[rows[:, 1]]
        else:
            h[:96] = h[144:240]
        alternate[k] = h
    defer, other, sign2 = build(a, alternate, dev)
    if not torch.equal(sign, sign2):
        raise ValueError("Link changed across questions")
    raw, mean, gap, p, _, _ = focus.unbind(-1)
    x = raw - mean
    y = (raw - other[..., 0]) / 2
    dual = torch.stack([x, y, p, (p - other[..., 3]) / 2, x * gap, y * gap], -1)
    diff = (read["mlpInput"].astype(float) - defer["mlpInput"].astype(float)).mean(1)
    return read, focus, sign, dual, diff


def ridge(train, test, topic):
    center = train.mean(0)
    x = train - center
    scale = (x * x).sum() / len(x)
    if scale < 1e-12:
        raise ValueError("No question difference")
    coef = np.linalg.solve((x @ x.T) / scale + np.eye(len(x)), 1.0 - 2 * topic)
    return (test - center) @ x.T @ coef / scale


@torch.no_grad()
def evaluate(
    net, tok, a, read, general, mid, f, sign, trust, matrix, external, old_matrix, hist
):
    x = signed(f, sign, trust)
    outside = torch.stack([m(x).squeeze(-1) for m in external])
    z = signed(mid, sign, trust)
    omit = x.clone()
    omit[..., 1::2] = 0.0
    outputs = []
    states = []
    sample = []
    gap = ratio = 0.0
    for i in range(48):
        slot = read([i])
        part = x[i]
        joint = bounded(part @ matrix)
        delta = torch.stack(
            [
                joint,
                bounded(z[i] @ old_matrix),
                bounded(part[..., :6] @ matrix[:6]),
                bounded(part[..., 6:] @ matrix[6:]),
                bounded(omit[i] @ matrix),
            ]
        )
        inputs = write(slot, delta[:, :, :, None, :])
        h, logits = slot.read(inputs)
        off = slot.read(slot.x)[1]
        gap = max(gap, float((off - slot.raw).abs().max()))
        ratio = max(ratio, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max()))
        if not logits.isfinite().all():
            raise ArithmeticError("Nonfinite output")
        # Recompute the joint write from a corrected audit record. Use the
        # same compute shape for both sides of the exact equality check.
        idx = torch.arange(64) ^ 1
        edited = part[:, idx]
        restored = bounded(edited[:, idx] @ matrix)
        if not torch.equal(restored, joint):
            raise ValueError("Damaged record was not restored")
        if i % 8 == 0:
            damaged = write(slot, bounded(edited @ matrix)[:, :, None, :])
            test = inputs.clone()
            test[0] = damaged
            _, wrong = slot.read(test)
            if not torch.allclose(wrong[0], logits[0, :, idx], rtol=0, atol=1e-5):
                raise ValueError("Edited observation inconsistent")
            test[0] = write(slot, restored[:, :, None, :])
            rh, ry = slot.read(test)
            if not torch.equal(rh, h) or not torch.equal(ry, logits):
                raise ValueError("Restored hidden mismatch")
            states.append(h[:, :, hist, 0])
        sample.append(joint[:, hist])
        outputs.append(logits[:, :, :, 0])
    if gap > 0.001 or ratio > 0.10001:
        raise ValueError("Bounds", gap, ratio)
    y = torch.stack(outputs, 1)
    inspection = torch.stack(sample)
    err = live(
        net,
        tok,
        read([0]),
        a["current"],
        a["family"],
        inspection,
        y[0, :, :, hist].numpy(),
    )
    control = old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(write(general, inspection[:24, 0]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("Interference")
    return {
        "logits": y.numpy(),
        "hidden": torch.stack(states).numpy(),
        "snapshot": inspection.numpy(),
        "external": outside.numpy(),
        **{"ordinary_" + k: v for k, v in control.items()},
    }, {"live": err, "gap": gap, "ratio": ratio, "history": hist}


def run(name, model, root, out):
    started = perf_counter()
    torch.set_num_threads(4)
    n = source.MODELS[name]
    dest = source.path(out, n + 2, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, tag):
        return io.load(root / f"rtm-autoresearch-{k}-prefix-repair-{tag}.json", PINS[k])

    a = load(6347, "dual-data")
    earlier = load(n - 54, "scope-" + name)
    current = load(n, "dual-" + name)
    base = load(n - 41, "offset-apply-" + name)
    b = load(6274, "stream-train")
    meta = json.loads(source.path(root, n, name).read_text())
    oldmeta = json.loads(
        (
            root / f"rtm-autoresearch-{n - 54}-prefix-repair-scope-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != oldmeta["revision"]
        or meta["question"] != oldmeta["question"]
    ):
        raise ValueError("Wrong revision or tokenizer")
    versions = [p._version for p in net.parameters()]
    dev, orig, link, train, dx = paired(a, earlier, True)
    held, focus, sign, test, dy = paired(a, current, False)
    prior = center(focus) / torch.from_numpy(base["scale"])
    np.testing.assert_allclose(orig.numpy(), base["devFeatures"], atol=1e-9, rtol=0)
    direct = ridge(dx, dy, a["train"])
    scale = train.square().mean(0).sqrt().clamp_min(1e-9)
    general = old.adapter.TwoWrites(
        net,
        name,
        {k: current[k][-48:].reshape(24, 2, current[k].shape[-1]) for k in old.FIELDS},
        meta,
    )

    def reader(data):
        def read(ix):
            return old.adapter.TwoWrites(
                net, name, {k: v[ix] for k, v in data.items()}, meta
            )

        return read

    params = []
    stats = []
    for j, seed in enumerate(SEEDS):
        trust = torch.from_numpy(b["probability"][j, 0])
        matrix, external, rows = fit(
            seed,
            a,
            reader(dev),
            (train / scale).clamp(-3, 3),
            link,
            trust,
            held["mlpInput"].shape[-1],
        )
        print("trained", name, seed, perf_counter() - started, flush=True)
        log, check = evaluate(
            net,
            tok,
            a,
            reader(held),
            general,
            prior.clamp(-3, 3),
            (test / scale).clamp(-3, 3),
            sign,
            trust,
            matrix,
            external,
            torch.from_numpy(base["matrix"][j]),
            (3, 60)[j],
        )
        params.append({**rows, **log})
        stats.append({"seed": seed, **check})
        print(name, stats[-1], perf_counter() - started, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed weights")
    io.save(
        dest,
        {
            "run": n + 2,
            "name": name,
            "registration": source.REG,
            "seconds": perf_counter() - started,
            "revision": rev,
            "mapped": mapped,
            "details": stats,
            "arms": ARMS,
            "sources": [PINS[k] for k in (6347, n - 54, n, n - 41, 6274)],
            "layout": "Internal logits by seed, arm, held report, linkage, history, display, A/B. External logits by seed, linear or tanh, report, linkage and history. Snapshot at the indicated history and hidden outputs every eighth report. Training index columns report, linkage, history, selected target. Ridge uses train-centered MLP differences. Last observation flipped and repaired on six reports.",
        },
        {
            "focus": focus.numpy(),
            "ridge": direct,
            "devFeatures": train.numpy(),
            "features": test.numpy(),
            "devLink": link.numpy(),
            "link": sign.numpy(),
            "scale": scale.numpy(),
            **{k: np.stack([p[k] for p in params]) for k in params[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
