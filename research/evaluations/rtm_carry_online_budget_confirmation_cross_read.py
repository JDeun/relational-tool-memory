"""R5576/5577. Frozen Qwen and Gemma reads on the same masked crossed records."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

REG = "eff00ba868bb9fd447415389a3e3fcdcd3f62b03"
LOCK = "a77b875b80ce228ab1f1d5f7c54093679db7c57abd2d5d816506bbd088e6c5e5"
KINDS = ("hidden", "preMLP", "coefficients", "write")
RUN = {"qwen": 5576, "gemma": 5577}
CALIBRATION = 550901


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def basename(name):
    return f"rtm-autoresearch-{RUN[name]}-confirmation-cross-{name}"


def orient(x):
    if (
        x.ndim != 3
        or x.shape[1:] != (2, 8)
        or not np.isfinite(x).all()
        or x[:, 0, 1:4].any()
    ):
        raise ValueError("Expected masked paired inputs")
    rows = torch.from_numpy(x)
    parts = []
    for roll in (0, 1, -1):
        y = rows.clone()
        y[:, 0, 4:7] = y[:, 0, 4:7].roll(roll, -1)
        parts.append(y)
    return torch.stack(parts)


def read_inputs(p):
    assert sha(p) == LOCK
    with np.load(p) as f:
        assert int(f["run"]) == 5575 and str(f["registration"]) == REG
        assert f["errors"].max() < 1e-10
        x = orient(f["x"])
        w = torch.from_numpy(f["w"])
        assert w.shape == (5, 2, 8, 8) and len(f["weights"]) == 5
        return x, w, f["weights"].tolist(), torch.from_numpy(f["legacy"]), f["target"]


def gemma_reader(model, out):
    import rtm_carry_online_budget_mmap as mapping
    import rtm_carry_online_current_alarm_port as port

    from research.runtime.rtm_gemma_cross_read import GemmaCrossRead

    assert os.environ["HF_DEACTIVATE_ASYNC_LOAD"] == "1"
    store = mapping.Backed(out)
    with (
        torch.enable_grad(),
        patch.object(mapping.loading, "_materialize_copy", store.copy),
    ):
        reader = port.Reader(model, "gemma-e2b")
    assert store.bytes > 10_000_000_000
    return reader, GemmaCrossRead(reader), store.bytes, port.MODELS["gemma-e2b"][0]


def qwen_reader(model):
    import rtm_carry_online_budget_confirmation_hidden as h

    with torch.enable_grad():
        reader = h.pred.model.net.Reader(model)
    return reader, h.WideInteraction(reader), 0, h.REVISION


def calibrate(net, gemma):
    if not gemma:
        import rtm_carry_online_budget_confirmation_hidden as h

        return h.scales(net)
    z = torch.from_numpy(np.random.default_rng(CALIBRATION).normal(0, 0.1, (512, 8, 2)))
    vals = net.read(z)
    rms = np.array(
        [
            float(x.square().mean().sqrt())
            for x in (net.legacy(z)[:, (3, 0)], *(vals[k] for k in KINDS))
        ]
    )
    if (rms <= 0).any() or not np.isfinite(rms).all():
        raise ValueError("Invalid calibration")
    return rms, rms[0] / rms[1:]


def sample(reader, net, gemma, probe, scale, w, legacy, target):
    import rtm_carry_online_adapter as model

    z = model.write(probe, w)
    if gemma:
        err = net.audit(z)
        old = net.legacy(model.write(legacy, w)).numpy()
        err["archived"] = float(abs(old - target).max())
        err["maxOff"] = max(err["experienceOff"], err["relationOff"])
    else:
        import rtm_carry_online_budget_confirmation_hidden as h

        err = dict(
            zip(
                ("legacy", "hidden", "relationOff", "experienceOff"),
                h.check(reader, net, z, scale[0]),
                strict=True,
            )
        )
        err["maxOff"] = max(err["experienceOff"], err["relationOff"])
    if (
        not np.isfinite(list(err.values())).all()
        or err["maxOff"] >= 1e-10
        or max(err.values()) >= 1e-8
    ):
        raise ArithmeticError(err)
    return err


def write_arrays(f, **data):
    if not f.exists():
        with f.open("xb") as fp:
            np.savez_compressed(fp, **data)
    with np.load(f) as check:
        assert set(check.files) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(check[k], v)
    return sha(f)


@torch.no_grad()
def run(name, model, p, out, *, spec=None):
    import rtm_carry_online_adapter as adapter

    from research.runtime.rtm_wide_interaction import controls

    start = perf_counter()
    gemma = name == "gemma"
    run_id, registration, source = (
        (RUN[name], REG, LOCK)
        if spec is None
        else (spec.run_id, spec.registration, spec.source)
    )
    tag = basename(name) if spec is None else spec.tag
    x, w, weights, legacy, target = read_inputs(p) if spec is None else spec.inputs(p)
    flat = x.reshape(-1, 2, 8)
    probe = x[:, np.linspace(0, x.shape[1] - 1, 8, dtype=int)].reshape(-1, 2, 8)
    print("inputs", name, len(flat), flush=True)
    reader, net, mapped, revision = (
        gemma_reader(model, out) if gemma else qwen_reader(model)
    )
    ordinary = reader.ordinary if gemma else reader.base.net.ordinary
    before = ordinary().clone()
    assert before.shape[0] == 6 and before.isfinite().all()
    mass = reader.mass if gemma else net.attention.mass
    rms, scale = calibrate(net, gemma) if spec is None else spec.calibrate(net, gemma)
    assert np.isfinite(scale).all() and (scale > 0).all()
    init = perf_counter() - start
    print("ready", mapped, init, scale.tolist(), flush=True)
    times = []
    errors = []
    digests = []
    for k, a in enumerate(w):
        err = sample(reader, net, gemma, probe, scale, a, legacy, target[k])
        errors.append(err)
        print("audit", k, err, flush=True)
        t = perf_counter()
        writes = adapter.write(flat, a)
        t1 = perf_counter()
        if gemma:
            results = []
            for i, b in enumerate(writes.split(128)):
                y = net.read(b)
                assert all(torch.isfinite(v).all() for v in y.values())
                results.append(torch.stack((y["hidden"], y["preMLP"])))
                if i % 80 == 0:
                    print("read", k, i * 128, len(flat), flush=True)
            values = torch.cat(results, 1)
        else:
            y = torch.cat([net.read(b)[1] for b in writes.split(256)])
            direct = controls(writes, mass, net.projected)
            assert all(torch.isfinite(v).all() for v in direct)
            values = torch.stack((y, direct[0]))
        t2 = perf_counter()
        z = values.reshape(2, 3, x.shape[1], 16).numpy()
        assert np.isfinite(z).all()
        times.append([t1 - t, t2 - t1])
        f = out / f"{tag}-{k}.npz"
        digest = write_arrays(
            f,
            run=run_id,
            registration=registration,
            source=source,
            revision=revision,
            seedIndex=k,
            weights=weights[k],
            reads=z,
            axes="view orientation record feature",
        )
        if spec is not None:
            err.update(spec.check(x, a, z, net, scale))
        digests.append(digest)
        print(f.name, digest, times[-1], flush=True)
    assert torch.equal(before, ordinary())
    assert sha(p) == source
    meta = {
        "run": run_id,
        "registration": registration,
        "source": source,
        "backbone": name,
        "weights": weights,
        "revision": revision,
        "digests": digests,
        "errors": errors,
        "ordinary": [6, 0],
        "rows": len(flat),
        "mapped": mapped,
        "rms": rms.tolist(),
        "scale": scale.tolist(),
        "mass": mass.tolist(),
        "projected": net.projected.tolist(),
        "kinds": list(KINDS),
        "calibration": CALIBRATION,
        "seconds": times,
        "init": init,
        "wall": perf_counter() - start,
    }
    dest = out / f"{tag}.json"
    if not dest.exists():
        with dest.open("x") as fp:
            json.dump(meta, fp, sort_keys=True, allow_nan=False, separators=(",", ":"))
            fp.write("\n")
    old = json.loads(dest.read_text())
    for k, v in meta.items():
        if k not in ("seconds", "init", "wall"):
            assert v == old[k], k
    print(dest.name, sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    a = argparse.ArgumentParser()
    a.add_argument("name", choices=RUN)
    for key in ("model", "source", "out"):
        a.add_argument(key, type=Path)
    args = a.parse_args()
    torch.set_num_threads(4)
    run(args.name, args.model, args.source, args.out)
