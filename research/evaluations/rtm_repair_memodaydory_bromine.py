"""BROMINE. Paired controls for a hidden, block-local sign reversal."""

import json
import math

import torch

DT = torch.float64
SCALE = 4 / 5
P_RATE = SCALE / 4 * (2 / 3)
C_RATE = SCALE * (4 / 9) * (2 / 3)


def generate(seed, n, old, m):
    """Return observations separately from target labels and transition signs."""
    if n < 1 or old < 0 or m < 1:
        raise ValueError("invalid row or observation counts")
    rng = torch.Generator().manual_seed(seed)

    def signs(mean=0, width=1):
        u = torch.rand((n, width), dtype=DT, generator=rng)
        return 2 * (u < (1 + mean) / 2).to(DT) - 1

    world = signs(0, 2)
    a, b = (SCALE * world).split(1, dim=1)
    h, d = signs(1 / 2), signs()
    natural = signs(h * d / 2, old)
    swapped = signs(h / 2)
    control = signs(2 * d / 3)
    new_h, new_d = h * signs(a), d * signs(b)
    s0, w = signs(), signs()
    s1 = s0 * signs(3 * new_h / 4)
    truth = torch.cat([s0, s1, s0 * s1, w], dim=1)

    def calibration(mean):
        g = signs(0, m)
        return g * signs(mean, m), g * signs(2 / 3, m)

    obs = torch.cat(
        [
            natural,
            swapped,
            control,
            *calibration(a / 4),
            *calibration(4 * b / 9),
            signs(s0 * w / 2, 2),
            signs(3 * s1 * w * new_d / 4),
            signs(3 * w / 4),
        ],
        dim=1,
    )
    return obs, truth, world


def parts(obs, old, m):
    if (
        old < 0
        or m < 1
        or obs.ndim != 2
        or obs.shape[1] != old + 4 * m + 6
        or obs.dtype != DT
    ):
        raise ValueError("expected FP64 rows of N, P, C, paired P/C controls, X, Y, J")
    return obs.split([old, 1, 1, m, m, m, m, 2, 1, 1], dim=1)


def past(natural, p, c):
    """Old H, D, HD from the four possible source worlds, before seeing the target."""
    h = natural.new_tensor([-1, -1, 1, 1])
    d = natural.new_tensor([-1, 1, -1, 1])
    nmatch = (natural.shape[1] + natural.sum(1, keepdim=True) * h * d) / 2
    # Old H prior, N and P have odds 3:1; C has odds 5:1.
    exp = nmatch + (h + 1) / 2 + (1 + p * h) / 2
    mass = 3**exp * (3 + 2 * c * d)
    norm = mass.sum(1, keepdim=True)
    return tuple((mass * axis).sum(1, keepdim=True) / norm for axis in (h, d, h * d))


def calibrated(total, rate):
    """Posterior mean of a or b, given the signed sum of block products."""
    return SCALE * torch.tanh(total * math.atanh(rate))


def paired(z, ref, shift=False):
    # Pair each Z with the next block's R in the same row for the shifted arm.
    return z * (ref.roll(-1, 1) if shift else ref)


def moments(obs, old, m, mode="matched"):
    natural, p, c, pz, pr, cz, cr, *_ = parts(obs, old, m)
    if mode == "ignore":
        return tuple(torch.zeros_like(p) for _ in range(3))
    h, d, k = past(natural, p, c)
    if mode == "trust":
        return h, d, k
    if mode not in ("matched", "reverse", "shift"):
        raise ValueError("unrecognized calibration mode")
    a = calibrated(paired(pz, pr, mode == "shift").sum(1, keepdim=True), P_RATE)
    b = calibrated(paired(cz, cr, mode == "shift").sum(1, keepdim=True), C_RATE)
    if mode == "reverse":
        a, b = -a, -b
    return h * a, d * b, k * a * b


def features(obs, old, m, mode="matched"):
    h, d, k = moments(obs, old, m, mode)
    x1, x2, y, j = obs[:, -4:].split(1, dim=1)
    u, v, t = (x1 + x2) * (2 / 5), y * (3 / 4), j * (3 / 4)
    return torch.cat((u * t, v * t * k, v * t * d, u * t * h, u * v * d, h, t), dim=1)


def audit():
    seed, n, old, m = 1734101, 4096, 1, 3
    obs, _, world = generate(seed, n, old, m)
    _, _, _, pz, pr, cz, cr, *_ = parts(obs, old, m)
    rows = []
    for name, z, ref, rate, direction in (
        ("P", pz, pr, P_RATE, world[:, :1]),
        ("C", cz, cr, C_RATE, world[:, 1:]),
    ):
        report = {"source": name, "expected": rate, "shift_expected": 0}
        for shift, key in ((False, "matched"), (True, "shift")):
            signals = paired(z, ref, shift)
            total = signals.sum(1, keepdim=True)
            estimate = calibrated(total, rate)
            report[key] = {
                "aligned": float((signals * direction).mean()),
                "aligned_sum": int((signals * direction).sum()),
                "sign_hit": float((total * direction > 0).to(DT).mean()),
                "mse": float((estimate - SCALE * direction).square().mean()),
            }
        rows.append(report)
    return {
        "seed": seed,
        "rows": n,
        "old": old,
        "m": m,
        "blocks_per_source": n * m,
        "checks": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), sort_keys=True, allow_nan=False))
