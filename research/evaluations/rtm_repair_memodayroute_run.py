"""R8513/14. Capture three isolated source policies on one frozen model."""

import sys
from functools import partial
from pathlib import Path

import rtm_repair_memodaymix_run as mix
import rtm_repair_memodayroute_data as data
import rtm_repair_memodaythird_run as common
from rtm_repair_memodaymix_grade import ARMS
from rtm_repair_memodayroute_pack import pack, unpack

_LOCAL = ("extra", "trust", "fixed", "wrongTrust", "wrongFixed")
_FIELDS = (*_LOCAL, "route")


def capture(tail, tok, d, device, archive, fitted, *, model):
    """Give the same reader one branch's observations, never its routing log."""
    n = len(d["sku"])
    for key in _FIELDS:
        shape = (3, 1, n) if key == "extra" else (3, n)
        if d[key].shape != shape:
            raise ValueError(f"Invalid branch layout for {key}")
    public = {key: value for key, value in d.items() if key not in _FIELDS}
    captures = []
    for branch in range(3):
        # Copies keep the other observations out of the corresponding array bases.
        panel = {**public, **{key: d[key][branch].copy() for key in _LOCAL}}
        captures.append(
            mix.capture(tail, tok, panel, device, archive, fitted, model=model)
        )

    packed = pack(captures)
    for branch, original in enumerate(captures):
        restored = unpack(packed, branch)
        for key, x in original.items():
            y = restored[key]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                raise AssertionError(f"Lossy capture of branch {branch}, field {key}")
    return packed


def run(name, path, root, out, device="cuda", dataset=data, base=8511):
    common.run(
        name,
        path,
        root,
        out,
        device,
        dataset,
        base,
        capture_fn=partial(capture, model=dataset.MODELS.index(name)),
        extra_fields=_FIELDS,
        arms=ARMS[:25] + ARMS[33:],
        layout=(
            "Branch order is adaptive, alternating and three consecutive echoes. "
            "Each has the R8506/07 seed and arm layout. The base_ fields are the "
            "first capture. xor1_ and xor2_ independently encode byte differences "
            "from that capture in row-major order."
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
