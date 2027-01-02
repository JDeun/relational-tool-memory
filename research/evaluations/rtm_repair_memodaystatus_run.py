"""R8659/60. Learn to interpret two status edits inside the frozen decoder."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaystatus_data as data
import rtm_repair_memodaystatus_layer as layer
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import asarray, make_tail, validate
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodaystatus_clock import benchmark
from rtm_repair_memodaystatus_sql import infer

scope = layer.scope


def stack(x):
    return asarray(torch.stack((x["h"], x["final"])))


def replay(tail, rec, w, writer, signed, dates):
    z, logits, delta = layer.intervene(tail, rec, w, signed)
    days = scope.lookup(z, dates)
    output, edit = scope.write(tail, rec, writer, days, "internal")
    return z, logits, delta, output, edit


@torch.no_grad()
def capture(
    tail, tok, public, ep, name, device, history=None, extension=None, trainer=None
):
    tr, _ = live.collect(tail, tok, public["trainPrompts"], device)
    a, lines = live.collect(tail, tok, public["prompts"], device)
    base, _ = live.collect(tail, tok, public["general"], device)
    out = {"train": stack(tr), "test": stack(a), "off": asarray(a["logits"])}
    center = tr["h"].float().mean(0)
    targets = torch.as_tensor(ep["trainY"], device=device)
    p = torch.arange(120, device=device) * 256 // 120
    selected = layer.pick(a, p)
    order = np.random.default_rng(865705).permutation(128)[:120]
    out["sample"] = order
    dates = torch.as_tensor(ep["dates"][order // 4], device=device)
    factors = history(ep) if history is not None else None
    sampled = p.cpu().numpy()
    fit = layer.fit if trainer is None else trainer
    options = {} if trainer is None else {"swap": public["trainSwap"]}
    rows = []
    for j, seed in enumerate(data.SEEDS):
        writer = torch.as_tensor(ep[name + "_internal_v"][j], device=device)
        w, loss = fit(tail, tr, targets, seed, "internal", **options)
        linear, direct_loss = fit(tail, tr, targets, seed, "matched", **options)
        raw, direct, logits = layer.grid_scores(tail, a, center, w, linear)
        values = scope.all_days(tail, a, writer, "internal")
        old = ep["base"]
        # A damaged calibration points to the other diagnostic channel.
        wrong = np.where(ep["newProbe"] == old, (old + 1) % 8, old)
        receipts, native = [], []
        for k, probe in enumerate((ep["newProbe"], wrong, ep["newProbe"])):
            status = infer(old, probe, ep["current"]).reshape(128, 2)[order]
            if history is not None:
                # Corrupt the prior delivery only, retaining the current calibration.
                status = infer(old, ep["newProbe"], ep["current"]).reshape(128, 2)[
                    order
                ]
                status *= history(ep, damage=k == 1)[sampled, order // 4]
            s = a["h"].new_tensor(status)
            z, src, delta, predicted, edit = replay(tail, selected, w, writer, s, dates)
            receipts.append(torch.cat((z[:, None], predicted), dim=1))
            if k == 0:
                for dx, expected in (
                    (delta, src[:, 0]),
                    (-delta, src[:, 1]),
                    (edit, predicted),
                ):
                    live_values, _ = validate(tail, lines, p, dx, expected, False)
                    native.append(asarray(live_values))
                general = live.general(tail, tok, public["general"], device, base, edit)
        rows.append(
            {
                "w": asarray(w),
                "linear": asarray(linear),
                "loss": asarray(torch.stack((loss, direct_loss))),
                "score": asarray(raw),
                "direct": asarray(direct),
                "logits": asarray(logits),
                "values": asarray(values),
                "receipt": asarray(torch.stack(receipts)),
                "native": np.stack(native),
                "general": general,
            }
        )
        if history is not None:
            original = torch.as_tensor(ep[name + "_original"][j], device=device)
            prev, _, prior_logits = layer.grid_scores(tail, a, center, original, linear)
            rows[-1].update(
                previous=asarray(prev), previousLogits=asarray(prior_logits)
            )
        if extension is not None:
            rows[-1].update(
                extension(
                    tail,
                    tok,
                    public,
                    ep,
                    device,
                    a,
                    lines,
                    base,
                    p,
                    order,
                    dates,
                    factors,
                    center,
                    w,
                    linear,
                    writer,
                    raw,
                    j,
                    out,
                )
            )
        print("validated", seed, flush=True)
        if j == 0:
            out.update(
                benchmark(
                    tail,
                    a,
                    ep,
                    center,
                    w,
                    linear,
                    writer,
                    raw[:, :2].contiguous(),
                    device,
                    factors=factors,
                )
            )
            print("profiled", flush=True)
    out.update({k: np.stack([row[k] for row in rows]) for k in rows[0]})
    return out


def run(
    name,
    path,
    root,
    out,
    device="cuda",
    *,
    config=data,
    first=8657,
    history=None,
    extension=None,
    trainer=None,
):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = config.MODELS.index(name)
    n = first + 2 + j
    dest = out / config.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, ep = [
        config.io.load(root / config.file(i, label).name, config.PINS[i])
        for i, label in ((first, "data"), (first + 1, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = make_tail(net, tok)
    versions = [t._version for t in net.parameters()]
    raw = capture(tail, tok, public, ep, name, device, history, extension, trainer)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    config.io.save(
        dest,
        {
            "run": n,
            "registration": config.REG,
            "sources": [config.PINS[first], config.PINS[first + 1]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seeds": config.SEEDS,
            "steps": 384,
            "batch": 128,
            "timed": ["internal", "copy", "matched", "compiled"],
            **getattr(config, "PROFILE", {}),
            "layout": "Cached post-encoding timings, 4 passes of 32 groups of 8. Live checks for both edits and day writing. Receipts in clean/damaged/restored order.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
