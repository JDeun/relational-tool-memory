"""R5601/02. Replay noisy-check records through frozen Qwen and Gemma weights."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_cross_reference as reference
import torch

read = reference.run
REG = "d830ff9b52a499cbd542480899e2835606e98a0a"
LOCK = "53c882248ab1ba81a424958d7d8f8e2a647e07981623ddc6eb5504b0bb796da9"
RUN = {"qwen": 5601, "gemma": 5602}


class Validity:
    registration = REG
    source = LOCK

    def __init__(self, name):
        self.run_id = RUN[name]
        self.gemma = name == "gemma"
        self.tag = f"rtm-autoresearch-{self.run_id}-confirmation-validity-{name}"

    def inputs(self, p):
        assert read.sha(p) == self.source
        with np.load(p) as f:
            assert int(f["run"]) == 5600 and str(f["registration"]) == REG
            assert str(f["source"]) == read.LOCK and float(f["error"]) < 1e-12
            x = read.orient(f["x"])
            assert x.shape == (3, 256, 2, 8)
            self.scales = f["scales"][int(self.gemma)]
            return (
                x,
                torch.from_numpy(f["w"]),
                f["weights"].tolist(),
                torch.from_numpy(f["legacy"]),
                f["check"],
            )

    def calibrate(self, net, gemma):
        assert gemma == self.gemma
        rms, _ = read.calibrate(net, gemma)
        z = torch.from_numpy(
            np.random.default_rng(read.CALIBRATION).normal(0, 0.1, (512, 8, 2))
        )
        words = net.legacy(z) if gemma else net.read(z)[0]
        size, scale = reference.calibration(words, rms)
        np.testing.assert_allclose(scale, self.scales, atol=1e-12, rtol=1e-12)
        rms[0] = size
        return rms, scale

    def check(self, rows, w, reads, net, scale):
        import rtm_carry_online_adapter as model

        saved = reads.reshape(2, 3, 4, 4, 16, 16)
        x = rows.reshape(3, 4, 4, 16, 2, 8)
        assert torch.equal(x[:, :, 1], x[:, :, 3])
        assert torch.equal(x[:, 1::2, 0], x[:, 1::2, 1])
        # Deliberately write a false report and replace it with the corrected one.
        # Neither pass can return a cached answer from the clean batch.
        errors = {}
        for j, key in ((2, "corruption"), (3, "restoration")):
            z = model.write(x[:, :, j].reshape(-1, 2, 8), w)
            if self.gemma:
                parts = [net.read(b) for b in z.split(128)]
                replay = torch.stack(
                    [torch.cat([a[k] for a in parts]) for k in read.KINDS[:2]]
                )
            else:
                from research.runtime.rtm_wide_interaction import controls

                pre = controls(z, net.attention.mass, net.projected)[0]
                replay = torch.stack((net.read(z)[1], pre))
            delta = (
                replay.numpy().reshape(2, 3, 4, 16, 16)
                - saved[:, :, :, j if j == 2 else 1]
            )
            errors[key] = float(abs(delta * scale[:2, None, None, None, None]).max())
        errors["repeat"] = float(
            abs(
                (saved[:, :, :, 1] - saved[:, :, :, 3])
                * scale[:2, None, None, None, None]
            ).max()
        )
        if not np.isfinite(list(errors.values())).all() or max(errors.values()) >= 1e-8:
            raise ArithmeticError(errors)
        return errors


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=RUN)
    for arg in ("model", "input", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    read.run(args.name, args.model, args.input, args.out, spec=Validity(args.name))
