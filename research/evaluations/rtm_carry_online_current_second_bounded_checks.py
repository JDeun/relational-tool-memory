"""R3226. Boundary, no-call proof, path weights and symmetry checks."""

import numpy as np
import rtm_carry_online_current_second_bounded as study
import torch

gate = study.gate
a = study.a


def main():
    cap = gate.CAP
    gaps = np.array([0.0, np.nextafter(cap, 0), cap, np.nextafter(cap, np.inf), 1.0])
    d = np.concatenate((gaps, -gaps))
    b = np.stack((d, np.zeros_like(d)), axis=1)
    x = np.zeros((len(d), 2, 2, 8))
    x[:, 0, 0, 0] = -np.sign(d) * 100
    x[:, 1, 0, 0] = np.sign(d) * 100
    expected = gate.decide(d, x[:, 0, 0, 0], x[:, 1, 0, 0])
    calls = []

    def read(rows):
        calls.append(len(rows))
        return rows[:, 0, 0]

    choice, active = gate.paired(b, x, read, True)
    np.testing.assert_array_equal(choice, expected)
    assert calls == [12] and active[2] and not active[3]
    assert choice[2] == 0 and choice[1] == -1 and choice[3] == 1
    calls.clear()
    gate.paired(b[~active], x[~active], read, True)
    assert not calls
    score, _, _ = study.inputs(gate.LOCK)
    z = score[-1, :, 1, 160:192]
    win, cost = study.decisions(z)
    order = np.arange(31, -1, -1)
    rev, rate = study.decisions(z[:, order])
    inv = np.zeros((32, 32), int)
    inv[a.I, a.J] = np.arange(len(a.I))
    np.testing.assert_array_equal(
        1 - win, rev[:, inv[31 - a.J, 31 - a.I]].swapaxes(-1, -2)
    )
    e = z[a.BASE]
    active = abs(gate.margin(e[a.I, :, None]) - gate.margin(e[a.J, None, :])) <= cap
    ref = (active * (a.W[:, None] * a.W[None, :])).sum() / len(a.I)
    assert abs(cost - ref) < 1e-15 and abs(cost - rate) < 1e-15
    print("boundary ties, skipped calls, symmetry and exact weighted path rates")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
