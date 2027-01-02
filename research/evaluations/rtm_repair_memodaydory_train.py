"""R9752. Frozen Dory, real directional derivatives and four training-only fits."""

import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_core as c
import rtm_repair_memodaydory_data as m
import torch
from rtm_repair_memodaydory_fit import fit
from rtm_repair_memodaydory_model import parallel


def gradients(net, ids, loc, k):
    pos = c.positions(loc)
    x = net.encode(ids).detach()
    dx = torch.zeros_like(x[pos[:2]], requires_grad=True)
    dz = torch.zeros_like(dx, requires_grad=True)

    def after(state):
        return c.shifted(state, pos, dz)

    z = net.finish(x, k, c.shifted(x, pos, dx), after)
    base = c.margin(net, z, pos)
    pre, late = torch.autograd.grad(base.sum(), (dx, dz))
    return [
        t.detach().cpu().numpy()
        for t in (c.features(x, pos), c.features(z.detach(), pos), pre, late, base)
    ]


@torch.no_grad()
def compare(net, ids, loc, fast):
    torch.manual_seed(975201)

    def noise(*shape):
        return torch.randn((2, 32, *shape), device=ids.device)

    values = (
        noise(8, 64),
        noise(3, 8, 64),
        noise(3, 96, 32),
        -noise(96).abs(),
        noise(3, 96).sigmoid(),
    )
    errors = [(fast(*values) - parallel(*values)).abs().max().item()]
    assert errors[0] < 1e-5
    a = ids[:2]
    for k in (1, 2):
        net.gdp = parallel
        idx = c.positions(loc[:2])[:2]
        ref = net.logits(a, k)[idx]
        net.gdp = fast
        alt = net.logits(a, k)[idx]
        single = net.logits(a[:1, : loc[0, 0].item() + 1], k)[0, -1]
        errors.extend(
            [(ref - alt).abs().max().item(), (alt[0] - single).abs().max().item()]
        )
        torch.testing.assert_close(ref, alt, atol=2e-3, rtol=1e-4)
        torch.testing.assert_close(alt[0], single, atol=2e-3, rtol=1e-4)
    net.gdp = parallel
    return np.asarray(errors)


def main(path, dest):
    from rtm_repair_memodaydory_fast import fast
    from rtm_repair_memodaydory_verify import verify

    reference = verify(dest.parent / "fixtures")
    panel = m.read(9749)
    ids, loc = c.pack(path, panel["train"], panel["train_index"])
    net = c.load(path, parallel)
    tokens, marks = [torch.tensor(x, device="cuda") for x in (ids, loc)]
    errors = compare(net, tokens, marks, fast)
    print("Maximum GPU differences", errors, flush=True)
    raw = {"checks": errors, "ids": ids, "loc": loc}
    wall = []
    peak = []
    results = []
    for k in (1, 2):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        parts = []
        for j in range(0, len(tokens), 8):
            if j % 64 == 0:
                c.exclusive()
                print("gradient", k, j, flush=True)
            parts.append(gradients(net, tokens[j : j + 8], marks[j : j + 8], k))
        results.append([np.concatenate(a) for a in zip(*parts, strict=True)])
        wall.append(perf_counter_ns() - start)
        peak.append(torch.cuda.max_memory_allocated())
    c.exclusive()
    for name, values in zip(
        ("x", "z", "pre", "late", "base"), zip(*results, strict=True), strict=True
    ):
        raw[name] = np.stack(values)
    start = perf_counter_ns()
    raw.update(fit(raw, panel["y"]))
    raw["fitNs"] = np.array(perf_counter_ns() - start)
    raw["trainNs"] = np.asarray(wall)
    raw["trainPeak"] = np.asarray(peak)
    assert all(np.isfinite(v).all() for v in raw.values())
    print("Training only", wall, peak, flush=True)
    m.io.save(
        dest / m.file(9752, "train").name,
        m.meta(
            9752,
            [9749],
            "Loop 1,2. Actual pre- and post-recurrence derivatives, scalar direct and rank-four writers, training only. CPU fixture errors, GPU delta-rule and vocabulary checks.",
            checkpoint=c.REV,
            sha=c.HASHES,
            reference=reference,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
        ),
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
