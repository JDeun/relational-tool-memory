"""R912/983/993/1105/1114/1116. Train a shared reversible log weight in a frozen LM for three competing explanations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import rtm_cause_mixture_fit as fit
import torch

train = fit.train
write, cross, BATCH = train.write, train.cross, train.BATCH
DIGEST = "5c3954392066b12598d721a091428881d2cf246699789fb3997a285b31c78357"
ALIGNED = "c11c61e2e1edbd8a3f9cf61ec86763432a69469fff1599f6af193cae63faf6ea"
TIMED = "412665497b1d4280124ee7de4ad953da9a930b388bdf9d760e3a32184f2db009"
TIMES = (0, 7, 15, 23, 31, 39, 47, 63)


def validate_inputs(data):
    version = data["run"]
    key = {911: DIGEST, 982: ALIGNED, 1111: TIMED}[version]
    assert write.projection.digest(data) == key
    keys = {"version", "x"} if version == 911 else {"version", "x", "before"}
    assert all(set(r) == keys for r in data["sets"][4:])
    return (1114 if version == 1111 else version + 1), key


def run(args, *, canonical=False):
    assert not args.output.exists()
    data = write.fresh.read(args.data)
    trained = getattr(args, "trained", None)
    if trained is not None:
        import rtm_timing_transfer as transfer

        assert canonical and getattr(args, "intervals", None) is None
        run_id, key = 1116, transfer.verify(data)
    else:
        run_id, key = validate_inputs(data)
        assert run_id != 1114 or canonical
    frozen = data["bridges"][args.model]
    assert frozen["bridge"] == write.hidden.sha256_file(args.bridge)
    assert frozen["public"] == write.hidden.sha256_file(args.public)
    runtime, bridge = write.hidden.load_runtime(args)
    assert frozen["layer"] == runtime.layer_path
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(
            write.projection.reshape(bridge.projection[:, 16:32])
        )
    public = json.loads(args.public.read_bytes())["public"]
    batch = runtime.batch([cross.tool_prompt(0)] * (3 * BATCH))
    zero = torch.zeros(8, 8, device=runtime.device)

    def odds(m, d, w, active=True):
        return runtime.odds(batch, bridge, write.write(m, d, w, active))

    def objective(m, d, w):
        with torch.no_grad():
            ref = odds(m, d, zero)
        return odds(m, d, w) - ref

    rows = data["sets"] if trained is not None else data["sets"][4:]
    prev, now = fit.inputs(rows, runtime.device)
    assert len(prev) == (16384 if trained is not None else 24576)
    learn = fit.fit
    details = {}
    intervals = getattr(args, "intervals", None)
    if intervals is not None:
        import rtm_carry_fit as recurrent

        assert run_id == 983 and not canonical
        assert write.hidden.sha256_file(intervals) == recurrent.DIGEST
        table, indices = recurrent.load(intervals, runtime.device)
        run_id = 1105
        details = {"intervals": recurrent.DIGEST}

        def learn(data, fn, device):
            return recurrent.train(data, fn, device, table, indices)

    if canonical:
        import rtm_orientation_fit as orientation

        assert run_id in (983, 1114, 1116)
        if run_id == 983:
            run_id = 993
        learn = orientation.train
        a, c, u = orientation.orient(prev, now)
        a2, c2, v = orientation.orient(prev.flip(-1), now.flip(-1))
        assert torch.equal(u, -v)
        for x, y in ((a, a2), (c, c2)):
            assert torch.equal(x[u != 0], y[u != 0])
        details = {"orientation": u.to(torch.int8).cpu().tolist()}
        prev, now = a, c
    with torch.no_grad():
        before = list(
            cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if trained is None:
        start = perf_counter()
        w, loss = learn(data, objective, runtime.device)
        torch.cuda.synchronize()
        training = perf_counter() - start
        print(args.model, "trained", training, flush=True)
    else:
        w = transfer.frozen(args, runtime.device)
        loss, training = [], 0.0
        details["trained"] = write.hidden.sha256_file(trained)
        print(args.model, "frozen", details["trained"], flush=True)
    assert w.isfinite().all() and w.norm() > 0

    @torch.no_grad()
    def read(a, c, w, active=True):
        m, d = fit.rotate(a, c)
        return odds(m, d, w, active).reshape(-1, 3)

    with torch.no_grad():
        outputs = []
        start = perf_counter()
        for n, (a, c) in enumerate(
            zip(prev.split(BATCH), now.split(BATCH), strict=True), 1
        ):
            outputs.append(torch.stack([read(a, c, zero), read(a, c, w)], 0))
            if n % 128 == 0:
                torch.cuda.synchronize()
                print(args.model, "held", n * BATCH, perf_counter() - start, flush=True)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        ref, learned = torch.cat(outputs, 1)
        assert ref.isfinite().all() and learned.isfinite().all()
        checks = {"first": float((learned[::64] - ref[::64]).abs().max())}
        points = (
            torch.arange(len(prev) // 64, device=runtime.device)[:, None] * 64
            + torch.tensor(TIMES, device=runtime.device)
        ).flatten()
        errors = []
        for idx in points.split(BATCH):
            a, c = prev[idx], now[idx]
            errors.append(
                torch.stack(
                    [
                        read(a, c, w, False) - read(a, c, zero, False),
                        read(a, c, w) - learned[idx],
                        read(a, c, zero) - ref[idx],
                        read(a.roll(1, 1), c.roll(1, 1), w) - learned[idx].roll(1, 1),
                        read(c, c, w) - read(c, c, zero),
                    ]
                )
                .abs()
                .amax((1, 2))
            )
        diff = torch.stack(errors).amax(0).cpu().tolist()
        checks.update(
            zip(
                ("withdraw", "restore", "remove", "rotate", "currentOnly"),
                diff,
                strict=True,
            )
        )
        after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
        ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(
        not p.requires_grad and p.grad is None
        for model in (runtime.model, bridge)
        for p in model.parameters()
    )
    proof = {
        **details,
        "run": run_id,
        "inputs": key,
        "model": args.model,
        "report": write.hidden.sha256_file(args.report),
        "trainSeconds": training,
        "readSeconds": elapsed,
        "peakBytes": torch.cuda.max_memory_allocated(),
        "matrix": w.cpu().tolist(),
        "loss": loss,
        "predictions": {
            "frozen": ref.cpu().tolist(),
            "learned": learned.cpu().tolist(),
        },
        "ordinary": ordinary,
        "checks": checks,
        "times": list(TIMES),
        "checkRows": len(points),
    }
    write.fresh.write(args.output, proof)
    print(args.model, "complete", checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", required=True)
    for k in ("checkpoint", "bridge", "report", "public", "data", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--canonical", action="store_true")
    parser.add_argument("--intervals", type=Path)
    parser.add_argument("--trained", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args, canonical=args.canonical)
