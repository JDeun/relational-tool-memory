"""R5691–92. Read separate old and recent reliability writes in a frozen last block."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from rtm_carry_online_budget_confirmation_source_live import Live

REG = "09f24d60e010dbd24c26bc7ff7d5acf2891215dd"
RUN = {"qwen": 5691, "gemma": 5692}
LENGTH = (1, 4, 16, 64)
SEED = 569100
KINDS = ("hidden", "preMLP", "coefficients", "direct", "main", "recent")
FP = torch.float64


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows():
    return np.array(
        [
            (length, d, i, j)
            for length in LENGTH
            for d in range(8)
            for i in range(9)
            for j in range(5 + d)
        ],
        dtype=np.int64,
    )


def encode(x):
    if x.ndim != 2 or x.shape[1] != 4 or x.dtype.kind not in "iu":
        raise ValueError("Expected integer state matrix")
    length, d, i, j = torch.tensor(x, dtype=FP).T
    if (
        not np.isin(x[:, 0], LENGTH).all()
        or not (
            (d >= 0) & (d < 8) & (i >= 0) & (i <= 8) & (j >= 0) & (j <= 4 + d)
        ).all()
    ):
        raise ValueError("Invalid observable state")
    a = (2 * i - 8) / 8
    b = (2 * j - 4 - d) / (4 + d)
    left = torch.stack((a, a.square(), torch.ones_like(a)), 1)
    right = torch.stack(
        (b, b.square(), d / 7, length.log2() / 6, torch.ones_like(b)), 1
    )
    rng = torch.Generator().manual_seed(SEED)
    w = torch.randn(3, 8, generator=rng, dtype=FP) / 3**0.5
    u = torch.randn(5, 8, generator=rng, dtype=FP) / 5**0.5
    z = 0.15 * torch.stack((left @ w, right @ u), -1).tanh()
    return z, w, u


@torch.no_grad()
def features(reader, z):
    columns = []
    times = []
    direct = (z / 0.1).flatten(1)
    for kind in KINDS:
        start = perf_counter()
        if kind == "direct":
            a, b = (z / 0.1).unbind(-1)
            h = torch.cat((a * b, (a + b) / 2**0.5), 1)
        elif kind in ("main", "recent"):
            h = torch.zeros_like(direct)
        else:
            h = torch.cat([reader.features(part, kind) for part in z.split(32)])
        x = direct if kind != "recent" else (z * z.new_tensor([0, 1]) / 0.1).flatten(1)
        columns.append(torch.cat((x, h), 1))
        times.append(perf_counter() - start)
        print(kind, times[-1], flush=True)
    return torch.stack(columns), times


@torch.no_grad()
def correction(reader, state, z, x):
    # Reverse only the observed old hit count, then correct it. Re-encode
    # from counts and re-run the block instead of selecting a saved answer.
    changed = state.copy()
    changed[:, 2] = 8 - changed[:, 2]
    reversed_z = encode(changed)[0]
    torch.testing.assert_close(reversed_z[..., 1], z[..., 1], rtol=0, atol=0)
    restored = changed.copy()
    restored[:, 2] = 8 - restored[:, 2]
    correct_z = encode(restored)[0]
    torch.testing.assert_close(correct_z, z, rtol=0, atol=0)

    def read(value):
        h = torch.cat([reader.features(part, "hidden") for part in value.split(32)])
        return torch.cat((value.flatten(1) / 0.1, h), 1)

    opposite = read(reversed_z)
    fixed = read(correct_z)
    index = {tuple(row): i for i, row in enumerate(state)}
    donor = np.array([index[tuple(row)] for row in changed])
    torch.testing.assert_close(opposite, x[0, donor], rtol=0, atol=1e-8)
    torch.testing.assert_close(fixed, x[0], rtol=0, atol=1e-8)
    return donor, opposite, fixed


def run(name, model, out):
    reader = Live(name, model, out)
    state = rows()
    z, w, u = encode(state)
    x, times = features(reader, z)
    donor, opposite, fixed = correction(reader, state, z, x)
    selected = [0, 155, 612, 947, 1225, 1699, 2030, len(z) - 1]
    live = reader.finish(z[selected])
    header = {
        "run": RUN[name],
        "registration": REG,
        "backbone": name,
        "seed": SEED,
        "kinds": KINDS,
        "length": LENGTH,
    }
    raw = dict(
        **header,
        rows=state,
        writes=z.numpy(),
        oldProjection=w.numpy(),
        recentProjection=u.numpy(),
        features=x.numpy(),
        opposite=opposite.numpy(),
        restored=fixed.numpy(),
        donor=donor,
        probes=selected,
    )
    dest = (
        out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-stop_live-{name}.json"
    )
    archive = dest.with_suffix(".npz")
    if not archive.exists():
        with archive.open("xb") as f:
            np.savez_compressed(f, **raw)
    with np.load(archive) as f:
        if set(f.files) != set(raw):
            raise ValueError("Field mismatch")
        for k, value in raw.items():
            np.testing.assert_array_equal(f[k], value)
    doc = dict(
        **header,
        raw=sha(archive),
        live=live,
        seconds=times,
        axes={
            "rows": "row by length, extra depth, old hits, recent hits",
            "writes": "row head channel",
            "features": "kind row (16 main writes then 16 interactions)",
            "opposite": "row feature old hits reversed",
            "restored": "row feature after correction",
            "seconds": "per method, excluding correction and full audit",
        },
    )
    if not dest.exists():
        with dest.open("x") as f:
            f.write(
                json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
    stored = json.loads(dest.read_text())
    for k in (*header, "raw"):
        np.testing.assert_array_equal(stored[k], doc[k])
    print(sha(dest), sha(archive), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.name, args.model, args.out)
