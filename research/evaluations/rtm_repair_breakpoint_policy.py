"""R7318. Align seven panels without using target answers or receipt quality."""

import numpy as np
import rtm_repair_fiveway_policy as prior
import rtm_repair_grounded_data as sixth
import rtm_repair_pairspan_data as seventh

io, PINS = prior.io, prior.PINS
REG = "b4e92a2cd9d40f7b8f14a374d0c18cb45d670ab3"
PANELS = (*prior.PANELS, (7300, sixth), (7312, seventh))
IDS = tuple(n for n, _ in PANELS)
SOURCES = (7294, 7300, 7301, 7302, 7303, 7312, 7313, 7314, 7315)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-breakpoint-{label}.json"


DEST = file(7318, "policy")


def load_data():
    return [io.load(src.DEST, PINS[n]) for n, src in PANELS]


def append(records):
    out = {
        k: np.concatenate([r[k] for r in records]) for k in ("raw", "state", "calls")
    }
    if (
        out["raw"].shape != (7, 2, 4, 128, 85)
        or not np.isin(out["raw"], (-1, 0, 1)).all()
    ):
        raise ValueError("Unexpected ballot grid")
    state = out["state"]
    calls = out["calls"]
    if (
        state.shape != (7, 17, 4, 2, 2, 2, 16)
        or calls.shape != state.shape
        or not np.isin(state, range(4)).all()
        or not np.isin(calls, range(3)).all()
    ):
        raise ValueError("Invalid inspection")
    w = np.arange(4)[None, None, :, None, None, None, None]
    if (
        ((calls == 0) & (state != w)).any()
        or ((calls == 0) != (calls[:, :, :, :, :1, :1] == 0)).any()
        or (calls != calls[:, :, :, :, :, :1]).any()
        or ((calls == 1) & (state != state[:, :, :, :, :, :1])).any()
    ):
        raise ValueError("Unobserved reply used")
    if (out["raw"][:, :, :, :, 0] != out["raw"][:, :, :1, :, 0]).any():
        raise ValueError("Inactive baseline depends on memory")
    return out


def align(bank, votes):
    # Slice the method axis first to preserve the model axis with NumPy indexing.
    for col, offset in enumerate((0, 1, 5)):
        stages = offset + np.arange(4) * (offset != 0)
        np.testing.assert_array_equal(bank[..., col], votes[..., 0][:, stages])


def report():
    records = [io.load(prior.DEST, PINS[7294])]
    for n, src in PANELS[5:]:
        data = io.load(src.DEST, PINS[n])
        policy = io.load(src.file(n + 3, "policy"), PINS[n + 3])
        bank = np.stack(
            [prior.bank(data, prior.get_raw(n, src, j), 1) for j in range(2)]
        )
        align(bank, policy["raw"])
        records.append(
            {
                "raw": bank[None],
                "calls": policy["calls"][None],
                "state": policy["state"][None],
            }
        )
    return {
        "run": 7318,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "panels": IDS,
        "pairs": prior.base.gain.PAIRS,
        "layout": "R7294 common late fusion and physical controls. Separate initial orientation, monitor, diagnostic choice and two inspection outcomes for every slot.",
    }, append(records)


if __name__ == "__main__":
    io.save(DEST, *report())
