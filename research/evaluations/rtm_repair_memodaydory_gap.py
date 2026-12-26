"""Paired initial write arithmetic on four-dimensional synthetic inputs."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "d9e0ed729121893bbe13b5e4bac0b10291ad103c"
MODES = ["half", "unit", "soft"]
META = {
    "registration": REG,
    "panels": 1128,
    "modes": MODES,
    "axes": ["scale", "bias", "different_reports", "ratio", "t"],
    "fields": ["d1", "d2", "d3", "d4", "direct", "directWithReport", "gap", "cap"],
    "dtypes": ["float32", "float64"],
}


def panel():
    slopes = [0.0] + [sign * 2.0 ** (-i) for sign in (-1, 1) for i in range(23)]
    return np.array(
        list(
            itertools.product((1 / 32, 1 / 4), (0, 1), (0, 1), (0.5, 1.0, 2.0), slopes)
        )
    )


def _compute(rows, dtype, swap):
    import torch
    import torch.nn.functional as F
    from rtm_repair_memodaydory_gap_model import paired_gap

    t = torch.as_tensor(rows, dtype=dtype)
    scale, bias, diff = t[0, :3].tolist()
    if not torch.all(t[:, :3] == t[0, :3]):
        raise ValueError("Incompatible fixture axes")
    x = torch.zeros((len(rows), 2, 4), dtype=dtype)
    x[:, :, 0] = 1
    x[:, 1, 1] = t[:, -1]
    x[:, 1] *= t[:, 3, None]
    report = torch.zeros_like(x)
    report[:, :, 2] = 1
    report[:, 1, 2] = 1 - 2 * diff
    if swap:
        x, report = x.flip(1), report.flip(1)
    x = x.reshape(-1, 4)
    report = report.reshape(-1, 4)
    sigma = torch.ones(1, dtype=dtype)
    v = torch.eye(4, dtype=dtype)
    a = torch.zeros((5, 4), dtype=dtype)
    a[:-1] = scale * v
    a[-1, 0] = bias
    p = torch.zeros((5, 1), dtype=dtype)
    p[1, 0], p[-1, 0] = scale, bias
    extra = torch.zeros((9, 1), dtype=dtype)
    extra[1, 0], extra[6, 0], extra[-1, 0] = scale, scale, bias
    direct = torch.ones((1, 1), dtype=dtype)
    result = []
    for mode in MODES:
        pair, gap, cap = paired_gap(x, (a, v, sigma), mode)
        c, g, b = paired_gap(x, (p, direct, sigma), mode)
        r, h, e = paired_gap(x, (extra, direct, sigma), mode, report)
        if not all(
            torch.equal(value, expected)
            for value, expected in ((g, gap), (h, gap), (b, cap), (e, cap))
        ):
            raise ArithmeticError("Mismatched paired features or limits")
        out = torch.cat((pair, c, r), 1).reshape(len(rows), 2, 6)
        if not torch.equal(out[:, 0], -out[:, 1]):
            raise ArithmeticError("Nonzero common component")
        result.append(torch.cat((out[:, 0], gap[:, None], cap[:, None]), 1))
    ordinary = F.normalize(x, dim=1) @ a[:-1] + a[-1]
    limit = 0.05 * x.norm(dim=1, keepdim=True)
    ordinary *= torch.clamp(
        limit / ordinary.norm(dim=1, keepdim=True).clamp_min(1e-12), max=1.0
    )
    post = (ordinary[::2] - ordinary[1::2]) / 2
    return torch.stack(result, 1).numpy(), post.numpy()


def compute(rows, name):
    import torch

    if name not in META["dtypes"]:
        raise ValueError("Unsupported precision")
    dtype = getattr(torch, name)
    normal = []
    post = []
    for part in np.split(rows, 8):
        x, y = _compute(part, dtype, False)
        r, s = _compute(part, dtype, True)
        np.testing.assert_array_equal(x[:, :, :6], -r[:, :, :6])
        np.testing.assert_array_equal(x[:, :, 6:], r[:, :, 6:])
        np.testing.assert_array_equal(y, -s)
        normal.append(x)
        post.append(y)
    return np.concatenate(normal), np.concatenate(post)


def capture(folder):
    arrays = {"panel": panel()}
    for name in META["dtypes"]:
        arrays[name], arrays[name + "_post"] = compute(arrays["panel"], name)
    io.save(folder / "gap.json", META, arrays)


def audit(folder, seal):
    from rtm_repair_memodaydory_gap_check import verify

    path = folder / "gap.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    } or set(raw) != {"panel", "float32", "float64", "float32_post", "float64_post"}:
        raise ValueError("Unexpected grid")
    np.testing.assert_array_equal(raw["panel"], panel(), strict=True)
    result = {}
    for name in META["dtypes"]:
        x, y = raw[name], raw[name + "_post"]
        if x.dtype != name or y.dtype != name:
            raise ValueError("Wrong dtype")
        result[name] = verify(raw["panel"], x, y)
    return {
        "seal": seal,
        "registration": REG,
        "panels": len(raw["panel"]),
        "modes": MODES,
        "verified": True,
        **result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_subparsers(dest="mode", required=True)
    for name in ("capture", "audit"):
        sub = mode.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name == "audit":
            sub.add_argument("seal")
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        print(
            json.dumps(audit(args.folder, args.seal), allow_nan=False, sort_keys=True)
        )
