"""R2365–2366. Relearn writes under signed verification effects."""

import sys
from pathlib import Path

import rtm_carry_online_current_alarm_direction as direction
import torch

fit = direction.fit
SOURCE = "0fa3ec0b3b2598fe34e25c1cf2773435121603fbf77373ec9426bd8d13c75928"
PATH = direction.PATH.with_name("rtm-autoresearch-2366-signed.npz")

if __name__ == "__main__":
    torch.set_num_threads(4)
    training, held = direction.load(SOURCE)
    fit.run(
        Path(sys.argv[1]), pooling=(training, held, SOURCE), output=PATH, signed=True
    )
