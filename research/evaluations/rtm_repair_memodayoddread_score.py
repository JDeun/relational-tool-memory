"""R9714. Compare odd readouts with both matched and unchanged controls."""

import numpy as np
import rtm_repair_memodayoddread_data as m
from rtm_repair_memodaymatchedfit_score import assess, compare


def evaluate(panel, bank, seal, base):
    s = assess(panel, bank, seal)
    s.update(compare(s["context"], base["context"]))
    s["better"] = s.pop("trained")
    gain = s["crossGain"][:, :, 3:9]
    lower = s["crossCi"][:, 0, 3:9, 0]
    s["vsBase"] = np.all((gain[:, 0] >= 8) & (lower > 0), axis=1) & np.all(
        gain[:, 1:] >= -1, axis=(1, 2)
    )
    return s


def report():
    out = evaluate(
        m.prev.prev.read(9693), m.prev.prev.read(9694), m.read(9713), m.prev.read(9709)
    )
    return m.meta(
        9714,
        [9693, 9694, 9709, 9713],
        "Stale paired accuracy, signed projection versus projected controls. Cross index j+1 references the unprojected matched arm j.",
        arms=m.ARMS,
        seed=946101,
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9714, "score"), *report())
