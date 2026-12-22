"""R8131. Public calibration for eight reporters per provenance group."""

import numpy as np
import rtm_repair_memopairwrite_data as source

io, PINS = source.io, source.PINS
REG = "42051d8a9f531d6cc3eae9a7bf116ef014996785"
SEED = 813101
POLICIES = ("mixture", "individual", "shared", "hardMAP", "flat", "zero")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoorigin-{label}.json"


DEST = file(8131, "policy")


def env(seed=SEED):
    rng = np.random.default_rng(seed)
    shared = rng.integers(2, size=1024)
    latent = rng.integers(2, size=(1024, 8))
    latent[shared == 1] = latent[shared == 1, :1]
    flags = rng.integers(2, size=(1024, 8, 6))
    mistakes = (
        rng.integers(16, size=flags.shape) < 1 + 6 * (flags ^ latent[..., None])
    ).astype(np.int64)
    changes = (rng.integers(4, size=(1024, 8, 2)) == 0).astype(np.int64)
    return shared, latent, flags, mistakes, changes


def sample(keys, seed=SEED):
    # Read the original responses in the first display for the chosen state.
    # Previous service approvals are constant across the four states.
    _, _, flag, errors, changes = env(seed)
    table = keys[512:1024].reshape(32, 4, 2, 2, 8)[:, :, 0, 0]
    state = changes @ np.array([2, 1])
    selected = table[np.arange(1024)[:, None] // 32, state]
    exact = selected[..., 4::2] ^ selected[..., 5::2]
    np.testing.assert_array_equal(exact, changes)
    return {
        "flag": flag[..., :4].copy(),
        "errors": errors[..., :4].copy(),
        "current": flag[..., 4:].copy(),
        "obs": exact ^ errors[..., 4:],
    }, exact


def acquire(public, exact, policy):
    replies = []

    def reveal(choice):
        if (
            replies
            or choice.shape != (1024, 8, 6)
            or choice.dtype.kind not in "iu"
            or not np.isin(choice, (0, 1)).all()
        ):
            raise ValueError("One service per reporter per policy")
        bit = np.take_along_axis(exact, choice, axis=2)
        replies.append((choice.copy(), bit.copy()))
        return bit

    out = policy(
        *(public[k].copy() for k in ("flag", "errors", "current", "obs")), reveal
    )
    if len(replies) != 1:
        raise ValueError("Missing review")
    np.testing.assert_array_equal(out["choice"], replies[0][0])
    np.testing.assert_array_equal(out["review"], replies[0][1])
    return out


def report():
    from rtm_repair_memoorigin_filter import infer

    keys = io.load(source.DEST, PINS[8122])["keys"]
    v, exact = sample(keys)
    out = acquire(v, exact, infer)
    return {
        "run": 8131,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8122]],
        "policies": POLICIES,
        "layout": "32 service pairs, 32 groups each with 8 reporters. Four labeled calibration errors per reporter. Current readings are private to each reporter. Original approval bits replayed from R8122. Each method has one simultaneous confirmation per reporter.",
    }, dict(**v, **out)


if __name__ == "__main__":
    io.save(DEST, *report())
