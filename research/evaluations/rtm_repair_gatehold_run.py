"""R6739/40. Replay fresh bilingual instructions with seven frozen readers."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_crossbody_run as cross
import rtm_repair_gatehold_capture as cap
import torch
from rtm_repair_gatehold_prefix import intent

REG, PINS, io = cap.REG, cap.PINS, cap.io
HEADS, prior, direct = cross.HEADS, cross.prior, cross.direct


def run(name, model, root, out, *, source=6735, tag="gatehold", reg=REG):
    start = perf_counter()
    torch.set_num_threads(4)
    j = cap.MODELS[name] - 6736
    capture = source + 1 + j
    n = capture + 3
    dest = out / f"rtm-autoresearch-{n}-prefix-repair-{tag}-apply-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    files = {}

    def load(i, label):
        f = root / f"rtm-autoresearch-{i}-prefix-repair-{label}.json"
        result = io.load(f, PINS[i])
        files[i] = json.loads(f.read_text())
        return result

    coef = load(6465, "routing-probe")["coef_" + name]
    scale = torch.from_numpy(load(6568 + j, "tied-apply-" + name)["scale"])
    dev = load(6645 + j, "guard-apply-" + name)
    readers = [prior.prev.loaded(dev, i) for i in range(2)]
    span = load(6620 + j, "span-" + name)
    a = load(6672, "crossbody-data")
    old = load(6673 + j, "crossbody-" + name)
    trained = load(6675 + j, "crossbody-apply-" + name)
    other = torch.from_numpy(trained["tangentMatrix"])
    data = load(source, tag + "-data")
    fresh = load(capture, tag + "-" + name)
    meta = files[capture]
    if (
        meta["registration"] != reg
        or meta["question"] != files[6620 + j]["question"]
        or files[6675 + j]["heads"] != list(HEADS)
        or meta["sources"] != [PINS[6673 + j], PINS[source]]
        or files[6675 + j]["seeds"] != list(prior.prev.SEEDS)
    ):
        raise ValueError("Incompatible readers, capture or vocabulary")
    for key in ("family", "language"):
        np.testing.assert_array_equal(data[key], a[key])
    packet = {k: np.concatenate([fresh[k], old[k][-96:]]) for k in cross.FIELDS}
    if any(len(x) != 1632 for x in packet.values()):
        raise ValueError("Display and defer length")
    strength, task = intent(span["middle_mean"], fresh["middle_mean"])
    result = {"strength": strength, "task": task}
    bank = torch.from_numpy(a["history"][j]).reshape(48, 128, 2, 2).transpose(0, 1)
    net, tok, rev, mapped = cap.cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or any(
            rev != files[i]["revision"] for i in (capture, 6673 + j, 6675 + j, 6645 + j)
        )
    ):
        raise ValueError("Unexpected checkpoint")
    versions = [p._version for p in net.parameters()]
    margins = np.empty((2, len(HEADS), 16, 48, 4, 2, 16))
    timing = np.empty((2, 16, 5))
    features = []
    gradients = []
    zero = []
    checks = []
    tangent_seconds = []
    for i in range(16):
        held, te, base = cross.layout(a, packet, span, coef, scale, i)
        score = torch.from_numpy(strength[48 * i : 48 * (i + 1)])
        x = prior.fit.encode(te, bank, base, score)
        empty = prior.fit.encode(te, torch.zeros_like(bank[0]), base, score)
        features.append(
            torch.cat([te, score[:, None, None].expand(-1, 2, 1)], -1).numpy()
        )
        slot = prior.reader(net, name, held, meta)(np.arange(48))
        tic = perf_counter()
        grad, b = direct.tangent(slot)
        tangent_seconds.append(perf_counter() - tic)
        torch.testing.assert_close(b, base, rtol=0, atol=0.001)
        gradients.append(grad.numpy())
        zero.append(b.numpy())
        for s, (matrix, heads) in enumerate(readers):
            margins[s, :, i], timing[s, i] = cross.evaluate(
                slot, base, x, grad, matrix, heads, other[s], empty
            )
            if i in (0, 7, 15):
                checks.append(
                    cross.live(
                        net,
                        tok,
                        slot,
                        data["full"][i * 48 : (i + 1) * 48],
                        a["family"],
                        x,
                        matrix,
                    )
                )
        print("paired", i + 1, 16, perf_counter() - start, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Parameter change")
    result.update(
        margin=margins.reshape(2, len(HEADS), 8, 2, 48, 4, 2, 16),
        features=np.stack(features).reshape(8, 2, 48, 2, 7),
        gradient=np.stack(gradients).reshape(8, 2, 48, -1),
        zero=np.stack(zero).reshape(8, 2, 48),
        timing=timing,
        tangentSeconds=np.array(tangent_seconds),
        live=np.asarray(checks),
    )
    dim = result["gradient"].shape[-1]
    cost = prior.prev.prior.cost(net, dim, readers[0][1], inputs=16)
    if cost != files[6645 + j]["cost"]:
        raise ValueError("Tail cost changed")
    cost["tangentFreshMAC"] = 2 * cost["internalMAC"] - 15 * dim
    cost["tangentCachedMAC"] = 17 * dim
    cost["tangentAmortized128"] = 17 * dim + (cost["internalMAC"] - 16 * dim) * 2 / 128
    io.save(
        dest,
        {
            "run": n,
            "registration": reg,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "heads": HEADS,
            "sources": [PINS[k] for k in sorted(files)],
            "seeds": prior.prev.SEEDS,
            "trainingSeconds": 0,
            "seconds": perf_counter() - start,
            "cost": cost,
            "layout": "Frozen R6645/46 adapters and R6675/76 tangent matrices, with no refitting. Reader margin by seed, head, style, role, ticket, condition, population, path. Tangent uses the native no-write offset for both fitted and shared matrix. Timing records shared projection, internal tail, both direct tangent reads with the second projection, both residual heads and maximum relative write norm. Tangent seconds include the no-write rerun and input gradient once per display pair.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
