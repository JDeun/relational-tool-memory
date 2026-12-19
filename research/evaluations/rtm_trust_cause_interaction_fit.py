"""R1673. Match the R1669 optimization with a joint-only readout."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_attention_fit as fit
import rtm_trust_cause_interaction as net
import torch

PATH = fit.seal.root / "rtm-autoresearch-1673-interaction.npz"
TIMES = fit.seal.root / "rtm-autoresearch-1673-times.json"
ARMS = net.KINDS + ("no_episode", "same_mixed", "no_relation")

if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, elapsed = fit.prepare(
        Path(sys.argv[1]), net.Reader, net.KINDS, ARMS, net.initial()
    )
    np.testing.assert_allclose(
        doc["joint"][ARMS.index("no_episode")], doc["joint"][-1], atol=1e-10, rtol=0
    )
    fit.save(doc, elapsed, PATH, TIMES, 1673)
