"""R8839. Monitor stable agreements while released probes look unreliable."""

import numpy as np
import rtm_repair_memodaystopflip_data as data


def allocate(groups, tie, active):
    """Promote one stable agreement for the last two arms without a fourth query."""
    priority = groups * 8 + tie
    stable = groups == 2
    first_rank = np.where(stable, tie, 8).min(axis=-1, keepdims=True)
    monitor = (stable & (tie == first_rank)) & active[..., None]
    promoted = np.where(monitor, -1, priority)
    ordinary = priority.argsort(-1).argsort(-1) < 3
    watched = promoted.argsort(-1).argsort(-1) < 3
    base = np.broadcast_to(ordinary, watched.shape)
    return np.stack((base, base, watched, watched), axis=1), monitor


def update(history, active, monitor, response, first):
    """Advance by one batch even without a monitor. Forget old runs on reset."""
    signal = np.where(monitor.any(-1), (monitor & (response == first)).any(-1), -1)
    history[~active] = -1
    history[..., :-1] = history[..., 1:]
    history[..., -1] = signal
    matches = (history == 1).sum(-1)
    override = np.where(matches >= 2, 2, signal == 1)
    return signal, override


def decide(first, groups, observed, old, failures, trials, override):
    """Compare the two likelihood products exactly, preserving first on ties."""
    counts = old[np.arange(len(first))[:, None], groups]
    # Represent the old error as bad / total, with a cap of exactly one half.
    total = 2 * (counts[..., 1] + 2)
    bad = np.minimum(2 * (counts[..., 0] + 1), total // 2)
    num = 2 * (failures + 1)
    den = np.full_like(num, 2 * (trials + 2))
    num[:, 0] = np.minimum(num[:, 0], den[:, 0] // 2)
    # The recovery arm uses 1/2 to suspend reversal or 1/5 to trust again.
    num[:, 3] = np.where(override, 1, num[:, 3])
    den[:, 3] = np.where(override == 2, 5, np.where(override == 1, 2, den[:, 3]))
    num, den = num[..., None], den[..., None]
    like = np.where(observed == first, den - num, num)
    keep = (total - bad) * like
    flip = bad * (den - like)
    return first ^ ((observed >= 0) & (flip > keep))


def stream(public, events, *, select_monitor=None):
    first, second, changed, tie = (
        public[k] for k in ("first", "second", "changed", "tie")
    )
    if any(x.shape != (64, 128, 8) for x in (first, second, changed, tie)):
        raise ValueError("Expected 64 streams with 128 eight-policy batches")
    if any(
        x.dtype.kind not in "biu" or not np.isin(x, [0, 1]).all()
        for x in (first, second, changed)
    ):
        raise ValueError("Expected binary records and version flags")
    if (np.sort(tie, axis=-1) != np.arange(8)).any():
        raise ValueError("Expected a permutation of public tie ranks")

    groups = np.where(first != second, 0, 2 - changed.astype(np.int64))
    calls = np.empty((2, 4, 64, 128, 8), dtype=np.int8)
    seen = np.empty_like(calls)
    choice = np.empty_like(calls)
    signal = np.empty((2, 64, 128), dtype=np.int8)
    override = np.empty_like(signal)
    history = np.full((2, 64, 3), -1, dtype=np.int8)
    old = np.zeros((8, 64, 3, 2), dtype=np.int64)
    failures = np.zeros((8, 2, 4, 64), dtype=np.int64)
    for t in range(128):
        source = next(events)
        u = t - data.DELAY
        if u >= 0:
            if (
                source is None
                or source.shape != (64, 8)
                or not np.isin(source, [0, 1]).all()
            ):
                raise ValueError("Invalid delayed report")
            match = groups[:, u, :, None] == np.arange(3)
            old[u % 8, ..., 0] = (match & (first[:, u] != source)[..., None]).sum(1)
            old[u % 8, ..., 1] = match.sum(1)
            prior = seen[:, :, :, u]
            failures[u % 8] = ((prior >= 0) & (prior != source)).sum(-1)
        elif source is not None:
            raise ValueError("Unexpected early feedback")

        # Every arm receives exactly three observations per released batch.
        trials = 3 * min(8, max(0, u + 1))
        errors = failures.sum(0)
        active = 2 * (errors[:, 3] + 1) > trials + 2
        eligible = (
            active
            if select_monitor is None
            else select_monitor(t, active, signal[..., :t])
        )
        if (
            eligible.shape != active.shape
            or eligible.dtype != bool
            or (eligible & ~active).any()
        ):
            raise ValueError("Invalid monitoring schedule")
        mask, monitor = allocate(groups[:, t], tie[:, t], eligible)
        response = events.send(mask)
        if (
            response.shape != mask.shape
            or not np.isin(response, [-1, 0, 1]).all()
            or not np.array_equal(response >= 0, mask)
            or not np.array_equal(response[:, ::2], response[:, 1::2])
        ):
            raise ValueError(
                "Expected the same three replies within each shared allocation"
            )
        calls[:, :, :, t] = mask
        seen[:, :, :, t] = response
        signal[:, :, t], override[:, :, t] = update(
            history, active, monitor, response[:, 3], first[:, t]
        )
        choice[:, :, :, t] = decide(
            first[:, t],
            groups[:, t],
            response,
            old.sum(0),
            errors,
            trials,
            override[:, :, t],
        )
    return {
        "calls": calls,
        "seen": seen,
        "choice": choice,
        "signal": signal,
        "override": override,
    }


def report():
    with data.channel() as events:
        logs = stream(data.read(8838), events)
    return {
        "run": 8839,
        "registration": data.REG,
        "sources": [data.PINS[8838]],
        "arms": data.ARMS,
        "layout": (
            "Error panel, arm, stream, batch, policy. Missing responses use -1. "
            "Signal and override omit arm and policy. Signal -1/0/1 means absent, "
            "disagreement or agreement. Override 0/1/2 retains the estimate, "
            "suspends reversal or assigns one-fifth error."
        ),
    }, logs


if __name__ == "__main__":
    data.io.save(data.file(8839, "policy"), *report())
