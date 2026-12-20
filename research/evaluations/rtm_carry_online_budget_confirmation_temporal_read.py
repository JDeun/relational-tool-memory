"""R5584. Read and restore chronological pairs with the same frozen Qwen block."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_cross_reference as reference
import rtm_carry_online_budget_confirmation_temporal_input as history
import torch

read = history.read
ROOT = history.source.ROOT
CAL = ROOT / (read.basename("qwen") + "-calibration.json")
CAL_LOCK = "68a2d8a305a310b2218a414d209876f2b5259268ecf3408cfa707b20c5bdb557"


def restored(grid):
    if grid.shape[-4:] != (2, 2, 2, 8):
        raise ValueError("Crossed pair required")
    # Apply independent record exchanges and undo them in reverse order.
    moved = grid.flip(-4).flip(-3)
    return moved.flip(-3).flip(-4)


class Temporal:
    run_id = 5584
    source = "674271b7e11ee30f24e42ac44a402cffe77acb4b24af50fb134d545331c3541b"
    registration = history.REG
    tag = "rtm-autoresearch-5584-confirmation-temporal-qwen"

    def inputs(self, p):
        assert read.sha(p) == self.source
        with np.load(p) as f:
            assert int(f["run"]) == 5583 and str(f["registration"]) == self.registration
            assert f["errors"].max() < 1e-10
            x = read.orient(f["x"])
            assert not x[..., 1, [1, 5, 6]].any()
            rows = f["index"].reshape(-1, 2, 2)
            live = rows[rows[:, 0, 0] >= 0]
            assert (live >= 0).all() and live.max() < x.shape[1]
            self.probe = live[np.linspace(0, len(live) - 1, 8, dtype=int)]
            self.weights = f["weights"].tolist()
            return x, torch.from_numpy(f["w"]), self.weights, None, [None] * 5

    def calibrate(self, net, gemma):
        assert not gemma and read.sha(CAL) == CAL_LOCK
        doc = json.loads(CAL.read_text())
        rms, _ = read.calibrate(net, False)
        z = torch.from_numpy(
            np.random.default_rng(read.CALIBRATION).normal(0, 0.1, (512, 8, 2))
        )
        size, scale = reference.calibration(net.read(z)[0], rms)
        np.testing.assert_allclose(scale, doc["scale"], rtol=1e-12, atol=1e-12)
        rms[0] = size
        return rms, scale

    def check(self, rows, w, reads, net, scale):
        import rtm_carry_online_adapter as model

        x = rows[:, self.probe]
        back = restored(x)
        assert torch.equal(x, back)
        # The original and the crossed states are all replayed from row tensors.
        y = net.read(model.write(back.reshape(-1, 2, 8), w))[1].numpy()
        ref = reads[0][:, self.probe].reshape(-1, 16)
        err = float(abs((y - ref) * scale[0]).max())
        assert err < 1e-8
        return {"restoration": err}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    read.run("qwen", args.model, history.DEST, ROOT, spec=Temporal())
