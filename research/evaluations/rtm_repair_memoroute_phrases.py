"""Held-out routing instructions, indexed by style, language, then source."""


def _both(use_slip):
    return use_slip, use_slip.translate(str.maketrans("FS", "SF"))


TEST = (
    (
        _both("Use the value from S as your answer and ignore the value from F."),
        _both("‘S’에서 나온 값을 답으로 고르고 ‘F’에서 나온 값은 무시하세요."),
    ),
    (
        _both("Treat S as the only valid source. Exclude F from consideration."),
        _both("정답을 정하는 유일한 근거는 ‘S’입니다. ‘F’는 판단에서 제외하세요."),
    ),
    (
        _both("Disregard F when choosing an option. Go by S alone."),
        _both("보기를 고를 때 ‘F’는 참고하지 마세요. ‘S’만 기준으로 삼으세요."),
    ),
    (
        _both(
            "The value from F does not count here. Pick the option that matches S instead."
        ),
        _both(
            "이번에는 ‘F’의 값은 쓰지 않습니다. ‘S’의 값과 일치하는 보기를 고르세요."
        ),
    ),
)
