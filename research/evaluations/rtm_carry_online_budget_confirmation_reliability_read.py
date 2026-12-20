"""R5607/08. Feed past successes and failures to two frozen readers."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_validity_read as base
import torch

read = base.read
REG = "cfd17d84354ea68c6d4c9ef4e77b77f41f740f6a"
LOCK = "b154b388525a27adb90a7f7786b15d2dcb6903a5cef20266727ca8ecbc14cbd2"
RUN = {"qwen": 5607, "gemma": 5608}
N = 74
ROWS = N * 4 * 8


class Reliability(base.Validity):
    registration = REG
    source = LOCK

    def __init__(self, name):
        super().__init__(name)
        self.run_id = RUN[name]
        self.tag = f"rtm-autoresearch-{self.run_id}-confirmation-reliability-{name}"

    def inputs(self, p):
        assert read.sha(p) == self.source
        with np.load(p) as f:
            assert int(f["run"]) == 5606 and str(f["registration"]) == REG
            assert str(f["previous"]) == base.LOCK
            x = read.orient(f["x"])
            assert x.shape == (3, ROWS, 2, 8)
            self.scales = f["scales"][int(self.gemma)]
            return (
                x,
                torch.from_numpy(f["w"]),
                f["weights"].tolist(),
                torch.from_numpy(f["legacy"]),
                f["check"],
            )

    def check(self, rows, w, reads, net, scale):
        import rtm_carry_online_adapter as model

        from research.runtime.rtm_wide_interaction import controls

        x = rows.reshape(3, N, 4, 8, 2, 8)
        saved = reads.reshape(2, 3, N, 4, 8, 16)
        assert torch.equal(x[:, :, 1], x[:, :, 3]) and torch.equal(
            x[:, :, 0, ::2], x[:, :, 0, 1::2]
        )

        def error(a):
            return float(abs(a * scale[:2, None, None, None, None]).max())

        errs = {
            "repeat": error(saved[:, :, :, 1] - saved[:, :, :, 3]),
            "future": error(saved[:, :, :, 0, ::2] - saved[:, :, :, 0, 1::2]),
        }
        for j, case in ((2, "corruption"), (3, "restoration")):
            # Recompute from the changed record and then from its correction.
            z = model.write(x[:, :, j].reshape(-1, 2, 8), w)
            parts = []
            for b in z.split(128 if self.gemma else 256):
                y = net.read(b)
                if self.gemma:
                    parts.append(torch.stack([y[n] for n in read.KINDS[:2]]))
                else:
                    pre = controls(b, net.attention.mass, net.projected)[0]
                    parts.append(torch.stack((y[1], pre)))
            replay = torch.cat(parts, 1).numpy().reshape(2, 3, N, 8, 16)
            errs[case] = error(replay - saved[:, :, :, j if j == 2 else 1])
        if not np.isfinite(list(errs.values())).all() or max(errs.values()) >= 1e-8:
            raise ArithmeticError(errs)
        return errs


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=RUN)
    for arg in ("model", "input", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    read.run(args.name, args.model, args.input, args.out, spec=Reliability(args.name))
