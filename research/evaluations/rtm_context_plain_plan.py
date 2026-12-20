"""Apply the original planning code to the punctuation-only control."""

import rtm_context_plan as plan

SOURCES = (
    "2ba789d7f52d6e4e66e502d5cb55e60fff7a411625ad47564e3209181a2fd050",
    "da697193891d9e558c6f8be2ddba9d39568a90df7cd442a80fb16b03bd036c32",
)
ORIGINAL = "6d445fce26e2d1acac2c11aeba99fd13b0ffcb6b94d6ce94a87c6d11502fe15a"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.run(True, SOURCES, ORIGINAL)
