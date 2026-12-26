"""R6537/38, R6547/48 and R6553/54. Replay both learned memory channels with time-varying trust."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_drift_capture as src
import rtm_repair_equivariant_run as prev
import torch

old = prev.old
replay = prev.replay
extended = prev.extended
REPLAY = prev.REPLAY
PINS = prev.PINS
io = prev.io


def gather(parts, ticket, observed, weight):
    # Group by text only after the sequential policy has finished.
    shape = weight.shape[:-1]
    keys = np.broadcast_to(ticket, shape).ravel()
    if len(keys) % 48 or not (np.bincount(keys, minlength=48) == len(keys) // 48).all():
        raise ValueError("Unbalanced tickets")
    index = np.argsort(keys, kind="stable")
    order = np.argsort(index)
    adjusted = parts[observed][None] * weight[..., None]
    bank = adjusted.reshape(-1, 2, 2)[index].reshape(48, -1, 2, 2)
    np.testing.assert_array_equal(
        bank.reshape(-1, 2, 2)[order], adjusted.reshape(-1, 2, 2)
    )
    return torch.from_numpy(bank), order


@torch.no_grad()
def evaluate(
    net,
    tok,
    read,
    a,
    features,
    raw,
    v,
    general,
    matrix,
    heads,
    pairs,
    mask=True,
    *,
    encode=extended,
    literal=None,
):
    t0 = perf_counter()
    parts = torch.from_numpy(v["part"])
    pure = parts[v["pure"]][:, None, :].expand(-1, 2, -1)
    output = []
    outside = []
    read_seconds = external_time = gap = ratio = 0.0
    samples = []
    logits = []
    restored = []
    for i in range(48):
        slot = read([i])
        gap = max(gap, float((slot.read(slot.x)[1] - slot.raw).abs().max()))

        def execute(x, slot=slot):
            delta = old.bounded(x @ matrix)
            inputs = old.write(slot, delta[:, None, :])
            h, y = slot.read(inputs)
            return h, y[:, 0], delta, inputs

        all_parts = torch.cat([pairs[i], pure])
        x = encode(features[i], all_parts, raw[i], mask)
        tic = perf_counter()
        outside.append(torch.stack([head(x[:-2]).flatten() for head in heads]))
        external_time += perf_counter() - tic
        margins = []
        tic = perf_counter()
        for batch in torch.split(x, 768):
            h, y, _, inputs = execute(batch)
            ratio = max(
                ratio, float(((inputs - slot.x).norm(dim=-1) / slot.norm).max())
            )
            if not torch.isfinite(y).all() or not torch.isfinite(h).all():
                raise ArithmeticError("Nonfinite replay")
            margins.append(old.balance(y))
        read_seconds += perf_counter() - tic
        row = torch.cat(margins)
        output.append(row)
        _, y, delta, _ = execute(x[REPLAY])
        if float((old.balance(y) - row[REPLAY]).abs().max()) > 0.001:
            raise ArithmeticError("Batch mismatch")
        samples.append(delta)
        logits.append(y)
        if i % 8 == 0:
            k = i // 8
            one = replay.correction(v, k)
            two = replay.correction(v, (k + 1) % 6)
            r = np.arange(len(one))
            bit = np.stack([r % 2, (r // 2) % 2])

            def recover(bit, one=one, two=two, r=r, i=i, execute=execute):
                ix = np.stack([one[r, bit[0]], two[r, bit[1]]], -1)
                return execute(encode(features[i], parts[ix], raw[i], mask))[:2]

            before, by = recover(bit)
            for arm in (0, 1):
                bit[arm] ^= 1
                wrong, wy = recover(bit)
                bit[arm] ^= 1
                after, ay = recover(bit)
                if not torch.equal(before, after) or not torch.equal(by, ay):
                    raise ArithmeticError("Correction failure")
                restored.append(
                    [
                        float((wrong - before).abs().max()),
                        float((wy - by).abs().max()),
                        int((wrong != before).flatten(1).any(1).sum()),
                        int((wy != by).flatten(1).any(1).sum()),
                    ]
                )
        if i % 12 == 11:
            print("read", i + 1, round(perf_counter() - t0, 2), flush=True)
    if gap > 0.001 or ratio > 0.10001 or np.min(restored) <= 0:
        raise ArithmeticError("Failed recovery or read bound")
    delta = torch.stack(samples)
    y = torch.stack(logits).numpy()
    err = old.live(net, tok, slot, a["current"], a["family"], delta, y)
    control = old.old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(old.write(general, delta[:24, 1]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("Inactive path changed")
    extra = {}
    if literal is not None:
        plain = literal.read(literal.x)[1]
        active = literal.read(old.write(literal, delta[:, 1]))[1]
        sample = torch.stack((literal.raw, plain, active))
        if (
            not torch.isfinite(sample).all()
            or (plain - literal.raw).abs().max() > 0.001
        ):
            raise ArithmeticError("Literal control mismatch")
        extra["literal"] = sample.numpy()
    margins = torch.stack(output).numpy()
    return {
        "margin": margins[:, :-2],
        "pure": margins[:, -2:],
        "external": torch.stack(outside, 1).numpy(),
        "repair": np.array(restored).reshape(6, 2, 4),
        "sample": y,
        **extra,
        **{"ordinary_" + k: w for k, w in control.items()},
    }, {
        "live": err,
        "gap": gap,
        "ratio": ratio,
        "seconds": perf_counter() - t0,
        "bankSeconds": read_seconds,
        "externalSeconds": external_time,
    }


def run(name, model, root, out, *, belief=False, channels=False):
    t = perf_counter()
    torch.set_num_threads(4)
    n = src.MODELS[name]
    j = n - 6533
    number = n + (14 if belief else 4)
    registration = "30e439f02bb9c40b8fe16e1fe6a393aeb02faebd" if belief else src.REG
    if channels:
        number = n + 20
        registration = "b16d1feea55b4cae9b39dd68c89e57423383574c"
    sources = [6412, 6517 + j, 6532, n, 6536]
    dest = src.path(out, number, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    a = load(6532, "drift-data")
    z = load(6536, "drift-trust")
    v = load(6412, "reweight-channel")
    prior = load(6517 + j, "equivariant-apply-" + name)
    current = load(n, "drift-" + name)
    meta = json.loads(src.path(root, n, name).read_text())
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    former = json.loads(
        (
            root
            / f"rtm-autoresearch-{6517 + j}-prefix-repair-equivariant-apply-{name}.json"
        ).read_text()
    )
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != former["revision"]
    ):
        raise ValueError("Wrong revision")
    versions = [p._version for p in net.parameters()]
    held, te = old.build(a, current, False)

    def read(ix):
        return old.old.adapter.TwoWrites(
            net, name, {k: u[ix] for k, u in held.items()}, meta
        )

    general = old.old.adapter.TwoWrites(
        net,
        name,
        {
            k: current[k][-48:].reshape(24, 2, current[k].shape[-1])
            for k in old.old.FIELDS
        },
        meta,
    )
    base = old.balance(torch.from_numpy(held["logits"]).double())
    scaled = (te / torch.from_numpy(prior["scale"])).clamp(-3, 3)
    features = prev.route(scaled, z["gate"][j])
    params = {
        k.removeprefix("joint_"): u for k, u in prior.items() if k.startswith("joint_")
    }
    if belief or channels:
        sources.append(6546)
        weight = load(6546, "drift-belief")["weight"][j]
    else:
        weight = z["weight"][j]
    if channels:
        sources.append(6552)
        parts = load(6552, "drift-channels")["arms"]
        if len(weight) != 1:
            raise ValueError("Expected one prior per model")
        weight = np.repeat(weight, len(parts), axis=0)
        banks = [
            gather(arm, z["ticket"], z["observed"], weight[:1])[0] for arm in parts
        ]
        bank = torch.cat(banks, dim=1)
        # Each per-ticket list contains three contiguous streams in rule order.
        keys = np.broadcast_to(z["ticket"], weight.shape[:-1]).ravel()
        order = np.argsort(np.argsort(keys, kind="stable"))
        restored = bank.numpy().reshape(-1, 2, 2)[order].reshape(*weight.shape, 2)
        for index, arm in enumerate(parts):
            np.testing.assert_array_equal(
                restored[index], arm[z["observed"]] * weight[index, ..., None]
            )
    else:
        bank, order = gather(v["part"], z["ticket"], z["observed"], weight)
    logs = []
    details = []
    for s, seed in enumerate(prev.SEEDS):
        matrix, heads = prev.loaded(params, s)
        print("replay", name, seed, tuple(bank.shape), flush=True)
        result, checks = evaluate(
            net, tok, read, a, features, base, v, general, matrix, heads, bank
        )
        result["margin"] = (
            result["margin"].reshape(-1)[order].reshape(weight.shape[:-1])
        )
        result["external"] = (
            result["external"].reshape(2, -1)[:, order].reshape(2, *weight.shape[:-1])
        )
        logs.append(result)
        details.append({"seed": seed, **checks})
        print("checked", seed, checks, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed model")
    io.save(
        dest,
        {
            "run": number,
            "registration": registration,
            "sources": [PINS[i] for i in sources],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - t,
            "cost": former["cost"],
            "details": details,
            "layout": "Frozen joint R6517/18 weights. Actual hidden writes and two matched direct readers in chronological order by seed, rule, scenario, population, path, time. General and restoration controls use R6522 convention.",
        },
        {
            "base": base.numpy(),
            "features": te.numpy(),
            "scale": prior["scale"],
            **{k: np.stack([r[k] for r in logs]) for k in logs[0]},
        },
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("name", choices=tuple(src.MODELS))
    for key in ("model", "root", "out"):
        cli.add_argument(key, type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--belief", action="store_true")
    mode.add_argument("--channels", action="store_true")
    run(**vars(cli.parse_args()))
