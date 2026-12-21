"""New paired example inputs and task wording for the held-out panel."""

INPUTS = (
    (
        ("[78, -97, 83, 92]", "[-84, -73, 89, -94]"),
        ("[97, 79, 91, -81]", "[-76, 95, -87, -72]"),
    ),
    (
        ("WEIẞGOLD", "ΑΝΕΜΟΣ"),
        ("ΓΕΡΑΝΟΣ", "DRAUẞEN"),
    ),
    (
        ('["79", "276", "94", "86"]', '["89", "72", "482", "95"]'),
        ('["97", "694", "84", "73"]', '["92", "78", "81", "851"]'),
    ),
    (
        ("-78.683", "-91.632"),
        ("-84.697", "-96.643"),
    ),
    (
        ('fern,"birch,cedar",pine', '"satin,silk",velvet,wool'),
        ('maple,yew,"ash,elm"', 'ruby,"pearl,opal",jade'),
    ),
    (
        ("[97, 81, 97, 76, 81]", "[87, 74, 91, 74, 91]"),
        ("[79, 96, 79, 96, 72]", "[89, 89, 93, 77, 93]"),
    ),
    (
        ("[93, 79, 81, 98]", "[85, 71, 74, 96, 88]"),
        ("[94, 82, 86, 73, 77]", "[89, 95, 72, 83]"),
    ),
    (
        ("ñandu\u0301", "z\u030clutý"),
        ("빛\u1102\u1161", "\u1100\u1175차"),
    ),
)

TEMPLATES = (
    (
        "Please process this batch using the rule that turns `{x}` into `{y}`.",
        "I need to reproduce a report. For the entry `{x}`, the expected result is `{y}`. Use that convention.",
    ),
    (
        "자료를 변환해 주세요. 예시 입력은 `{x}`이고 원하는 결과는 `{y}`입니다.",
        "예전 작업표와 같은 방식으로 처리해 줘. 입력 칸에는 `{x}`, 결과 칸에는 `{y}`라고 적혀 있어.",
    ),
)
