"""English requests with observable examples. IO_EN is for verification only."""

EN = (
    (
        (
            "Set up the meter so a trace of `[16,-24,9]` gives a reading of `49`.",
            "I'm rebuilding a report. Can you process the entries `[-18,23,-7]` so I get `48`?",
        ),
        (
            "Set up the meter so a trace of `[22,-54,13]` gives a reading of `19`.",
            "I'm rebuilding a report. Can you process the entries `[-31,26,11]` so I get `6`?",
        ),
    ),
    (
        (
            "For our catalog, the tag `GROẞ` should come out as `groß`. Can you apply that convention?",
            "Match the proof for this badge. It takes `OﬀSITE` and prints `oﬀsite` with U+FB00 in the middle.",
        ),
        (
            "For our catalog, the tag `WEIẞ` should come out as `weiss`. Can you apply that convention?",
            "Match the proof for this badge. It takes `COﬀEE` and prints `coffee` with U+0066 U+0066 in the middle.",
        ),
    ),
    (
        (
            'Set up the bin display so `["65","8","37","125"]` appears as `["8", "37", "65", "125"]`.',
            'Can you replicate the archive view that takes `["240","36","5","19"]` and shows `["5", "19", "36", "240"]`?',
        ),
        (
            'Set up the bin display so `["44","17","2","143"]` appears as `["143", "17", "2", "44"]`.',
            'Can you replicate the archive view that takes `["9","74","290","25"]` and shows `["25", "290", "74", "9"]`?',
        ),
    ),
    (
        (
            "When the measured offset is `-28.625`, I need the chart to show `-29`.",
            "Please match the old instrument's display. A sensor value of `-43.125` should read `-44`.",
        ),
        (
            "When the measured offset is `-26.375`, I need the chart to show `-26`.",
            "Please match the old instrument's display. A sensor value of `-68.75` should read `-68`.",
        ),
    ),
    (
        (
            'Import this palette row `plum,"dawn,sky",gold` as `["plum", "dawn,sky", "gold"]`.',
            'Can you match the label printer? It takes `"jade,leaf",mint,sage` and expects `["jade,leaf", "mint", "sage"]`.',
        ),
        (
            r'Import this palette row `rose,"snow,ice",lilac` as `["rose", "\"snow", "ice\"", "lilac"]`.',
            r'Can you match the label printer? It takes `"maple,oak",birch,ash` and expects `["\"maple", "oak\"", "birch", "ash"]`.',
        ),
    ),
    (
        (
            "For the scanner log `[84,35,51,35,84]`, can you give me the badge list `[84, 35, 51]`?",
            "Make the route planner turn the stops `[29,13,29,76,13]` into `[29, 13, 76]`.",
        ),
        (
            "For the scanner log `[72,16,23,16,72]`, can you give me the badge list `[16, 23, 72]`?",
            "Make the route planner turn the stops `[52,41,52,89,41]` into `[41, 52, 89]`.",
        ),
    ),
    (
        (
            "Match the lab's spread calculation. The readings `[29,37,23,31]` should give `5.0`.",
            "For the times `[53,43,77,67]`, can you recreate the dashboard's variability score of `13.0`?",
        ),
        (
            "Match the lab's spread calculation. The readings `[27,7,15,9]` should give `9.0`.",
            "For the times `[18,34,22,28]`, can you recreate the dashboard's variability score of `7.0`?",
        ),
    ),
    (
        (
            "For this menu, convert `pin\u0303a` (U+006E U+0303 in the middle) to `piña` (U+00F1 there).",
            "The tag importer needs `gru\u0308n` with U+0075 U+0308 to come through as `grün` with U+00FC.",
        ),
        (
            "For this menu, convert `mañana` (U+00F1 in the middle) to `man\u0303ana` (U+006E U+0303 there).",
            "The tag importer needs `für` with U+00FC to come through as `fu\u0308r` with U+0075 U+0308.",
        ),
    ),
)


IO_EN = (
    (
        (("[16,-24,9]", "49"), ("[-18,23,-7]", "48")),
        (("[22,-54,13]", "19"), ("[-31,26,11]", "6")),
    ),
    (
        (("GROẞ", "groß"), ("OﬀSITE", "oﬀsite")),
        (("WEIẞ", "weiss"), ("COﬀEE", "coffee")),
    ),
    (
        (
            ('["65","8","37","125"]', '["8", "37", "65", "125"]'),
            ('["240","36","5","19"]', '["5", "19", "36", "240"]'),
        ),
        (
            ('["44","17","2","143"]', '["143", "17", "2", "44"]'),
            ('["9","74","290","25"]', '["25", "290", "74", "9"]'),
        ),
    ),
    (
        (("-28.625", "-29"), ("-43.125", "-44")),
        (("-26.375", "-26"), ("-68.75", "-68")),
    ),
    (
        (
            ('plum,"dawn,sky",gold', '["plum", "dawn,sky", "gold"]'),
            ('"jade,leaf",mint,sage', '["jade,leaf", "mint", "sage"]'),
        ),
        (
            ('rose,"snow,ice",lilac', r'["rose", "\"snow", "ice\"", "lilac"]'),
            ('"maple,oak",birch,ash', r'["\"maple", "oak\"", "birch", "ash"]'),
        ),
    ),
    (
        (("[84,35,51,35,84]", "[84, 35, 51]"), ("[29,13,29,76,13]", "[29, 13, 76]")),
        (("[72,16,23,16,72]", "[16, 23, 72]"), ("[52,41,52,89,41]", "[41, 52, 89]")),
    ),
    (
        (("[29,37,23,31]", "5.0"), ("[53,43,77,67]", "13.0")),
        (("[27,7,15,9]", "9.0"), ("[18,34,22,28]", "7.0")),
    ),
    (
        (("pin\u0303a", "piña"), ("gru\u0308n", "grün")),
        (("mañana", "man\u0303ana"), ("für", "fu\u0308r")),
    ),
)
