"""R5898. Exact replay from blinded model archives, real probes and fresh target calls."""

import json

import numpy as np
import rtm_identifier_verify as replay
import rtm_priority_score as active
import rtm_retrieval_nonlinear_score as nonlinear
import rtm_retrieval_verify as primary

pin = primary.plan.locks.PINS


def main():
    primary.main()
    for n, module in (
        (5893, nonlinear.ext),
        (5894, nonlinear),
        (5895, active.obs),
        (5896, active.plan),
        (5897, active),
    ):
        meta, arrays = module.report()
        replay.compare(module.DEST, pin[n], arrays)
        ref = json.loads(module.DEST.read_text())
        for k, val in meta.items():
            if json.loads(json.dumps(val)) != ref[k]:
                raise ValueError(f"Changed metadata {n} {k}")
        if n == 5897:
            # Cross-check the two forecast contrasts on all 12 tools.
            diff = arrays["tool"][:, 1, [1, 3]] - arrays["tool"][:, 1, :1]
            np.testing.assert_allclose(
                diff.mean(-1), arrays["delta"][:, :2], atol=1e-12, rtol=0
            )
            first = primary.io.load(primary.final.DEST, pin[5891])
            extra = primary.io.load(nonlinear.DEST, pin[5894])
            unverified = np.concatenate(
                [first["before"][:, 0, :4], extra["before"][:, 0, 1:]], axis=1
            )
            np.testing.assert_allclose(
                arrays["mean"][:, :, 6], unverified, atol=1e-12, rtol=0
            )
    print(
        "Verified eleven archives including nonlinear control and priority interventions."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
