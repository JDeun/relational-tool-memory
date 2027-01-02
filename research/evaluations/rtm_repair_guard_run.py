"""R6645/46. Learn the internal write on paired roles and measure both decisions."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_guard_capture as src
import rtm_repair_guard_fit as fit
import rtm_repair_span_run as frozen
import torch

prev = fit.prev
old = prev.old
io = src.io
PINS = src.PINS
ROLES = ("action", "literal")
CONDITIONS = [2, 4, 5, 6]


def layout(data, packet, role, coef, scale):
    prompt = data["current" if role == "action" else "literal"]
    current = {}
    for key in (*old.old.FIELDS, "middle"):
        first = packet[key][:96] if role == "action" else packet["literal_" + key]
        current[key] = np.concatenate((first, packet[key][96:]))
    focus = prev.probe.predict(prev.probe.design(current, False), coef)
    held, te = old.build(data, current, False)
    features = fit.fusion.focus((te / scale).clamp(-3, 3), focus, True)
    base = old.balance(torch.from_numpy(held["logits"]).double())
    return held, features, base, prompt


def encode(features, parts, raw, mask):
    if not mask:
        raise ValueError("Agreement mask required")
    return fit.encode(features[..., :6], parts, raw, features[..., 0, 6])


def reader(net, name, record, meta):
    def read(ix):
        return old.old.adapter.TwoWrites(
            net, name, {k: v[ix] for k, v in record.items()}, meta
        )

    return read


@torch.no_grad()
def reduced(read, x, raw, v, bank, matrix):
    """Remove just the interaction. Separately remove both histories but retain raw."""
    scores = []
    empty = []
    tic = perf_counter()
    for i in range(48):
        slot = read([i])

        def apply(z, slot=slot):
            u = old.bounded(z @ matrix)
            return old.balance(slot.read(old.write(slot, u[:, None, :]))[1][:, 0])

        z = encode(x[i], bank[i], raw[i], True)
        z[..., 8:] = 0
        scores.append(torch.cat([apply(b) for b in z.split(768)]))
        null = encode(x[i], torch.zeros_like(bank[i, :1]), raw[i], True)
        empty.append(apply(null)[0])
    result = torch.stack(scores)
    if not torch.isfinite(result).all():
        raise ArithmeticError("Invalid reduced margins")
    return result.numpy(), torch.stack(empty).numpy(), perf_counter() - tic


def run(name, model, root, out):
    t = perf_counter()
    torch.set_num_threads(4)
    n = src.MODELS[name]
    j = n - 6643
    dest = src.path(out, n + 2, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    z = load(6642, "guard-data")
    train = load(n, "guard-" + name)
    meta = json.loads(src.path(root, n, name).read_text())
    if meta["registration"] != src.REG:
        raise ValueError("Unknown capture")
    scale = torch.from_numpy(load(6568 + j, "tied-apply-" + name)["scale"])
    coef = load(6465, "routing-probe")["coef_" + name]
    v = load(6412, "reweight-channel")
    net, tok, rev, mapped = old.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
    ):
        raise ValueError("Invalid model")
    versions = [p._version for p in net.parameters()]
    dev = [layout(z, train, r, coef, scale) for r in ROLES]
    joint = {k: np.concatenate([a[0][k] for a in dev]) for k in old.old.FIELDS}
    x = torch.cat([a[1] for a in dev])
    base = torch.cat([a[2] for a in dev])
    strength = torch.from_numpy(z["trainScore"][j].ravel())
    dim = joint["mlpInput"].shape[-1]
    fits = []
    for s, seed in enumerate(prev.SEEDS):
        fitted = fit.fit(
            seed, reader(net, name, joint, meta), x, base, strength, v, z, s, dim
        )
        print("fit", name, seed, fitted[3], flush=True)
        fits.append(fitted)
    result = {k: np.stack([r[2][k] for r in fits]) for k in fits[0][2]}
    cost = prev.prior.cost(net, dim, fits[0][1], inputs=16)
    # Evaluation text and measured histories are opened only after fitting.
    a = load(6619, "span-data")
    packet = load(6620 + j, "span-" + name)
    orig = json.loads(
        (
            root / f"rtm-autoresearch-{6620 + j}-prefix-repair-span-{name}.json"
        ).read_text()
    )
    if orig["revision"] != rev or orig["question"] != meta["question"]:
        raise ValueError("Input tokenizer")
    both = load(6591, "replica-trust")
    trace = {
        k: both[k][j] if k in ("gate", "weight") else both[k]
        for k in ("gate", "weight", "ticket", "observed")
    }
    w = trace["weight"][CONDITIONS]
    bank, order = frozen.reuse.gather(
        v["part"], trace["ticket"][CONDITIONS], trace["observed"][CONDITIONS], w[None]
    )
    display = old.old.general.gold()
    general = old.old.adapter.TwoWrites(
        net,
        name,
        {
            k: packet[k][-48:].reshape(24, 2, packet[k].shape[-1])[
                np.arange(24)[:, None], display
            ]
            for k in old.old.FIELDS
        },
        meta,
    )
    result.update(display=display, devFeatures=x.numpy(), devBase=base.numpy())
    details = {}
    for r, role in enumerate(ROLES):
        held, te, raw, prompt = layout(a, packet, role, coef, scale)
        read = reader(net, name, held, meta)
        score = torch.from_numpy(z["heldScore"][j, r])
        features = torch.cat([te, score[:, None, None].expand(-1, 2, 1)], -1)
        result[role + "_base"] = raw.numpy()
        result[role + "_features"] = features.numpy()
        logs = []
        details[role] = []
        for s, (matrix, heads, record, elapsed) in enumerate(fits):
            print("evaluate", role, s, flush=True)
            log, check = frozen.reuse.evaluate(
                net,
                tok,
                read,
                {"current": prompt, "family": a["family"]},
                features,
                raw,
                v,
                general,
                matrix,
                heads,
                bank,
                encode=encode,
            )
            zero, null, seconds = reduced(read, features, raw, v, bank, matrix)
            log["zero"] = zero
            log["null"] = null
            for k in ("margin", "zero"):
                log[k] = log[k].ravel()[order].reshape(w.shape[:-1])
            ext = log["external"].astype(float) + raw.numpy()[None, :, None]
            log["external"] = ext.reshape(2, -1)[:, order].reshape(2, *w.shape[:-1])
            details[role].append({**check, "zeroSeconds": seconds})
            print("done", role, s, check["live"], seconds, flush=True)
            logs.append(log)
        result.update({role + "_" + k: np.stack([u[k] for u in logs]) for k in logs[0]})
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Frozen model changed")
    io.save(
        dest,
        {
            "run": n + 2,
            "name": name,
            "revision": rev,
            "registration": src.REG,
            "mapped": mapped,
            "seconds": perf_counter() - t,
            "sources": [
                PINS[k] for k in (6412, 6465, 6568 + j, 6591, 6619, 6620 + j, 6642, n)
            ],
            "traceDigest": frozen.trace_digest(trace),
            "conditions": CONDITIONS,
            "fitSeconds": [r[3] for r in fits],
            "cost": cost,
            "details": details,
            "layout": "Paired training curves and weights. Full, no interaction, no history and matched residual outputs. Chronological actor outputs by seed, condition, population, path, time. External adds a reader axis after seed, already includes base. Null is per ticket.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
