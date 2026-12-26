"""R8128. Online review timing with one check per service block."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _forecast, _map
from rtm_repair_memodrifttrust_filter import _normalize, _records


def _observe(joint, report, flag, bits):
    # All policies infer the interpretation of the flag, which may flip.
    mixed = (15 * joint + joint[:, :, ::-1]) / 16
    forecast = _forecast(mixed.reshape(-1, 4, 4)).reshape(mixed.shape)
    error = np.where(flag[:, None] != np.arange(2), 7 / 16, 1 / 16)
    likelihood = np.where(
        report[:, None, None] == bits, 1 - error[..., None], error[..., None]
    )
    return _normalize(forecast * likelihood[:, None, :, None, :])


def _gain(states, bits):
    # The best final state for either possible exact bit, weighted by its
    # probability, contributes the largest joint mass with that bit.
    checked = states[:, bits == 0].max(1) + states[:, bits == 1].max(1)
    return checked - states.max(1)


def _select(t, gain, flag, used):
    block, offset = divmod(t, 6)
    mask = np.zeros_like(used)
    if offset % 2 == block % 2:
        chance = offset // 2
        mask[:, 1 + chance] = True
        mask[:, 0] = gain >= (0.20, 0.15, 0.0)[chance] - 1e-12
        mask[:, 4] = (flag == 1) | (chance == 2)
    return mask & ~used


def infer(initial, obs, flag, reveal):
    """Choose with public observations, then apply the single callback for that tick."""
    dims = (2, 128, 24)
    initial = _records(initial, dims[:2])[:, 0]
    obs, flag = (_records(a, dims) for a in (obs, flag))
    if not np.isin(initial, np.arange(4)).all():
        raise ValueError("Invalid initial states")
    pre = np.empty((256, 24, 6), np.int64)
    paths = np.empty_like(pre)
    review = np.empty_like(pre)
    gain = np.empty((256, 24), np.float64)
    shadow = np.full((256, 24), -1, np.int64)
    used = np.zeros((256, 6), bool)
    # The final two slots follow the real adaptive choices, but omit one
    # review. Alternating slots lets each copy run forward exactly two ticks.
    joint = np.broadcast_to(
        np.eye(4)[initial, None, None, None, :] / 8, (256, 8, 2, 4, 4)
    )
    for t in range(24):
        bits = _BITS[t % 2]
        if not (np.isin(obs[:, t], (0, 1)).all() and np.isin(flag[:, t], (0, 1)).all()):
            raise ValueError("Expected binary reports and flags")
        before = _observe(joint, obs[:, t], flag[:, t], bits)
        states = before[:, :6].sum(axis=(2, 3))
        pre[:, t] = _map(states)
        gain[:, t] = _gain(states[:, 0], bits)
        if t % 6 == 0:
            used.fill(False)
        mask = _select(t, gain[:, t], flag[:, t], used)
        used |= mask
        reply = _records(reveal(t, mask.reshape(2, 128, 6).copy()), (2, 128, 6))
        if not ((reply[~mask] == -1).all() and np.isin(reply[mask], (0, 1)).all()):
            raise ValueError("Expected exactly the requested review bits")
        review[:, t] = reply

        fixed = np.concatenate((reply, reply[:, [0, 0]]), axis=1)
        compatible = (fixed[..., None] == -1) | (fixed[..., None] == bits)
        joint = _normalize(before * compatible[:, :, None, None, :])
        after = _map(joint.sum(axis=(2, 3)))
        paths[:, t] = after[:, :6]
        slot = 6 + t % 2
        if t >= 2:
            shadow[:, t - 2] = np.where(review[:, t - 2, 0] >= 0, after[:, slot], -1)
        joint[:, slot] = before[:, 0]

    return {
        "pre": pre.reshape(*dims, 6),
        "paths": paths.reshape(*dims, 6),
        "review": review.reshape(*dims, 6),
        "gain": gain.reshape(dims),
        "shadow": shadow.reshape(dims),
    }
