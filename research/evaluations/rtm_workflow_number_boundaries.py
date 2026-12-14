"""Check complete integer literals rather than substrings of formatted quantities."""

import json

from rtm_service.workflow_summary import owned_integer


RECORD = "COPY-19"
EXAMPLES = (
    ("en", "COPY-19 count is 7.", "7"),
    ("es", "COPY-19 confirma 7 copias.", "7"),
    ("ja", "COPY-19は7部です。", "7"),
    ("ko", "COPY-19의 수량은7부입니다.", "7"),
    ("en", "COPY-19 count=0.", "0"),
    ("es", "COPY-19 confirma 16 copias.", "16"),
    ("ja", "COPY-19は42部です。", "42"),
    ("ko", "COPY-19의 수량은 12부입니다.", "12"),
    ("en", "COPY-19 has −7.", None),
    ("ja", "COPY-19は－7部です。", None),
    ("ko", "COPY-19는 ＋7부입니다.", None),
    ("en", "COPY-19 has ±7.", None),
    ("ja", "COPY-19は７．5部です。", None),
    ("en", "COPY-19 has ١٫5.", None),
    ("es", "COPY-19 tiene 1 000 copias.", None),
    ("es", "COPY-19 tiene 1 000 copias.", None),
    ("en", "COPY-19 has 1 000 copies.", None),
    ("ko", "COPY-19는 1 000부입니다.", None),
    ("en", "COPY-19 has 1,000 copies.", None),
    ("en", "COPY-19 has 7.5 copies.", None),
    ("en", "COPY-19 has 7e3 copies.", None),
    ("ja", "COPY-19は7％です。", None),
    ("en", "COPY-19 has 7:30.", None),
    ("en", "COPY-19 has -7.", None),
)


def run():
    rows = [{"language": language, "source": statement, "expected": expected,
             "observed": owned_integer(statement, RECORD)}
            for language, statement, expected in EXAMPLES]
    return {"run": 429, "accepted": all(row["observed"] == row["expected"] for row in rows),
            "wrongFragmentsBound": sum(row["expected"] is None and row["observed"] is not None for row in rows),
            "validIntegersPreserved": sum(row["expected"] is not None and row["observed"] == row["expected"] for row in rows),
            "approvedCustomerCases": 0, "cases": rows}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
