"""R9657. Reconstruct the timing sample independently and verify all seven gates."""

import numpy as np
import rtm_repair_memodaypartial_data as m
from rtm_repair_memodaycausesplit_check import check


def report():
    index = m.read(9648)["index"]
    truth = m.read(9649)["truth"][0]
    seal, gates, saved = map(m.read, (9653, 9655, 9656))
    raw_indices = seal["indices"][0, 0, 1]
    selected = np.array([raw_indices[s // 16, 1, s] for s in range(32)])
    rng = np.random.default_rng(963401)
    plan = (
        selected % 3,
        selected // 3,
        np.stack([rng.permutation(11) for _ in range(32)]),
    )
    for i in range(2):
        check(
            m.read(9651 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            truth,
            seal["scores"][i],
            plan,
            gates["hooks"][i],
            gates["superior"][i],
        )
    return m.meta(
        9657,
        [9648, 9649, 9651, 9652, 9653, 9655, 9656],
        "Rebuild the first half-copy timing route, all report bits, score margins, hit throughput and CUDA allocations.",
    ), {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "efficient": saved["efficient"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9657, "check"), *report())
