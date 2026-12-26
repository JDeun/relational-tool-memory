"""R6777/78. Reuse all seven readers with the newly recorded instruction inputs."""

import sys
from pathlib import Path

import rtm_repair_cautious_capture as capture
import rtm_repair_gatehold_chain as chain


def run(name, model, root, out):
    spec = {"source": 6773, "tag": "cautious", "reg": capture.REG}
    n, digest = chain.validate(name, root, count=136, **spec)
    print("input", n, digest, flush=True)
    chain.run.PINS.setdefault(n, digest)
    chain.run.run(name, model, root, out, **spec)


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
