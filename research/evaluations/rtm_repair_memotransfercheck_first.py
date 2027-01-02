"""Original arithmetic rules for the first eight fields of the transfer panel."""

FIELDS = (
    "stained glass",
    "farriery",
    "marionettes",
    "origami",
    "dog grooming",
    "candle making",
    "watch repair",
    "soap carving",
)


def pairs():
    """Return two tool implementations, three inputs and literal return values."""
    return (
        # Stained glass
        (
            "came_strip_length",
            (
                "Run lead strips along all interior grid seams.",
                "Wrap the panel perimeter with the requested number of lead strips.",
            ),
            (
                lambda w, h, cols, rows, layers: w * (rows - 1) + h * (cols - 1),
                lambda w, h, cols, rows, layers: 2 * (w + h) * layers,
            ),
            (79, 48, 3, 3, 1),
            (121, 51, 6, 4, 1),
            (55, 63, 7, 6, 2),
            (254, 254, 618, 344, 653, 472),
        ),
        (
            "frit_mix_grams",
            (
                "Allow a fixed scoop of frit for each colored pane.",
                "Spread frit evenly by area and include a reserve for the kiln test.",
            ),
            (
                lambda panes, scoop, area, rate, reserve: panes * scoop,
                lambda panes, scoop, area, rate, reserve: area * rate + reserve,
            ),
            (23, 12, 31, 7, 25),
            (29, 16, 44, 10, 24),
            (37, 7, 26, 8, 19),
            (276, 242, 464, 464, 259, 227),
        ),
        (
            "glass_shipment_slots",
            (
                "Pad each pane separately and count the slots occupied.",
                "Pad a stack of panes only at its two ends and count occupied slots.",
            ),
            (
                lambda panes, thick, pad, board, slot: (
                    (panes * (thick + 2 * pad) + slot - 1) // slot
                ),
                lambda panes, thick, pad, board, slot: (
                    (panes * thick + 2 * board + slot - 1) // slot
                ),
            ),
            (7, 6, 1, 14, 5),
            (9, 3, 3, 11, 8),
            (5, 9, 2, 23, 6),
            (12, 14, 11, 7, 11, 16),
        ),
        (
            "glass_rack_capacity",
            (
                "Count rectangular blanks stacked upright in narrow compartments.",
                "Turn each blank a quarter turn before filling the same rack.",
            ),
            (
                lambda width, height, a, b: (width // a) * (height // b),
                lambda width, height, a, b: (width // b) * (height // a),
            ),
            (82, 63, 20, 31),
            (97, 72, 24, 35),
            (61, 93, 23, 29),
            (8, 6, 8, 6, 6, 8),
        ),
        # Farriery
        (
            "horseshoe_nail_stock",
            (
                "Supply loose nails for each shoe plus a single box of spares.",
                "Supply nails in prepacked sets for each horse.",
            ),
            (
                lambda horses, shoes, nails, spares, pack: (
                    horses * shoes * nails + spares
                ),
                lambda horses, shoes, nails, spares, pack: horses * pack,
            ),
            (7, 4, 6, 14, 26),
            (11, 4, 5, 16, 24),
            (13, 2, 7, 44, 16),
            (182, 182, 236, 264, 226, 208),
        ),
        (
            "farrier_route_fee",
            (
                "Charge the longer of a mileage minimum and the actual round trip.",
                "Bill a callout fee plus the distance to the stable one way.",
            ),
            (
                lambda km, rate, minimum, call: max(2 * km, minimum) * rate,
                lambda km, rate, minimum, call: call + km * rate,
            ),
            (17, 3, 38, 85),
            (31, 4, 42, 124),
            (47, 3, 32, 92),
            (114, 136, 248, 248, 282, 233),
        ),
        (
            "bar_stock_offcuts",
            (
                "Count shoe blanks cut from separate bars and discard the offcuts.",
                "Join all bars first and then cut strips at the longer blank size.",
            ),
            (
                lambda bars, length, blank, longer: bars * (length // blank),
                lambda bars, length, blank, longer: (bars * length) // longer,
            ),
            (11, 146, 46, 59),
            (14, 175, 61, 64),
            (9, 137, 49, 50),
            (33, 27, 28, 38, 18, 24),
        ),
        (
            "shoe_fitting_minutes",
            (
                "Set aside time for each hoof, then clean the tools once.",
                "Work in pairs of hooves and reset between consecutive pairs.",
            ),
            (
                lambda hooves, each, clean, pair, reset: hooves * each + clean,
                lambda hooves, each, clean, pair, reset: (
                    ((hooves + 1) // 2) * pair + ((hooves - 1) // 2) * reset
                ),
            ),
            (16, 7, 15, 13, 5),
            (28, 4, 13, 9, 3),
            (12, 9, 8, 17, 6),
            (127, 139, 125, 165, 116, 132),
        ),
        # Marionettes
        (
            "marionette_cord_cm",
            (
                "Measure cord from bar height and subtract the connected limb height.",
                "Use standard lengths for all strings and add one shared rigging allowance.",
            ),
            (
                lambda n, bar, limb, std, extra: n * (bar - limb),
                lambda n, bar, limb, std, extra: n * std + extra,
            ),
            (9, 147, 65, 78, 36),
            (13, 131, 56, 80, 10),
            (6, 154, 81, 75, 25),
            (738, 738, 975, 1050, 438, 475),
        ),
        (
            "puppet_cast_slots",
            (
                "Count simultaneous puppets from the number of hands required per figure.",
                "Limit the cast by bar positions, reserving some positions for scenery.",
            ),
            (
                lambda players, hands, bars, positions, reserved: players * 2 // hands,
                lambda players, hands, bars, positions, reserved: (
                    bars * positions - reserved
                ),
            ),
            (14, 3, 3, 4, 5),
            (11, 2, 4, 3, 1),
            (16, 2, 3, 6, 4),
            (9, 7, 11, 11, 16, 14),
        ),
        (
            "puppet_joint_count",
            (
                "Count joints shared by adjacent links along each articulated limb.",
                "Add a single body hinge to a fixed count of joints per limb.",
            ),
            (
                lambda figures, limbs, links, joints: figures * limbs * (links - 1),
                lambda figures, limbs, links, joints: figures * (limbs * joints + 1),
            ),
            (19, 4, 6, 3),
            (21, 6, 5, 4),
            (14, 4, 5, 2),
            (380, 247, 504, 525, 224, 126),
        ),
        (
            "marionette_cue_seconds",
            (
                "Allow the two puppets to move together, then pause after each cue.",
                "Move the puppets one after another, with a single final pause.",
            ),
            (
                lambda cues, first, second, pause, end: (
                    cues * (max(first, second) + pause)
                ),
                lambda cues, first, second, pause, end: cues * (first + second) + end,
            ),
            (27, 4, 12, 8, 15),
            (18, 7, 3, 5, 10),
            (29, 11, 6, 3, 20),
            (540, 447, 216, 190, 406, 513),
        ),
        # Origami
        (
            "origami_sheet_waste",
            (
                "Measure spare area after cutting the largest square out of a sheet.",
                "Measure unused paper after cutting the required small squares.",
            ),
            (
                lambda w, h, side, num: w * h - min(w, h) ** 2,
                lambda w, h, side, num: w * h - num * side**2,
            ),
            (42, 35, 7, 25),
            (53, 36, 12, 12),
            (71, 49, 14, 9),
            (245, 245, 612, 180, 1078, 1715),
        ),
        (
            "folding_crane_minutes",
            (
                "Distribute cranes across folders equally and time the last folder.",
                "Run a single continuous folding line after a setup period.",
            ),
            (
                lambda cranes, people, each, setup, pace: (
                    ((cranes + people - 1) // people) * each
                ),
                lambda cranes, people, each, setup, pace: setup + cranes * pace,
            ),
            (67, 5, 13, 15, 3),
            (36, 5, 11, 16, 2),
            (54, 3, 13, 19, 3),
            (182, 216, 88, 88, 234, 181),
        ),
        (
            "modular_origami_bundles",
            (
                "Use the same number of two-color units from each supply.",
                "Mix the two supplies freely into larger units.",
            ),
            (
                lambda red, blue, each, mixed: min(red, blue) // each,
                lambda red, blue, each, mixed: (red + blue) // mixed,
            ),
            (72, 24, 5, 12),
            (93, 86, 4, 11),
            (67, 71, 3, 9),
            (4, 8, 21, 16, 22, 15),
        ),
        (
            "crease_marks",
            (
                "Count internal creases on sheets subdivided into equal pleats.",
                "Mark crease lines in both directions of a rectangular grid.",
            ),
            (
                lambda sheets, pleats, cols, rows: sheets * (pleats - 1),
                lambda sheets, pleats, cols, rows: sheets * (cols + rows - 2),
            ),
            (17, 11, 6, 8),
            (26, 9, 7, 5),
            (35, 13, 12, 4),
            (170, 204, 208, 260, 420, 490),
        ),
        # Dog grooming
        (
            "dog_drying_time",
            (
                "Dry dogs in batches while each station runs at the same pace.",
                "Hand dry dogs one at a time and brush them as a group.",
            ),
            (
                lambda dogs, stations, cycle, hand, brush: (
                    ((dogs + stations - 1) // stations) * cycle
                ),
                lambda dogs, stations, cycle, hand, brush: dogs * hand + brush,
            ),
            (17, 4, 26, 7, 11),
            (23, 3, 33, 8, 41),
            (14, 2, 31, 13, 24),
            (130, 130, 264, 225, 217, 206),
        ),
        (
            "grooming_towels",
            (
                "Provide a set of towels for each dog with a fixed number in reserve.",
                "Stock towels per salon shift with a separate cleaning batch each day.",
            ),
            (
                lambda dogs, each, spares, shifts, kit: dogs * each + spares,
                lambda dogs, each, spares, shifts, kit: (shifts + 1) * kit,
            ),
            (24, 3, 7, 5, 17),
            (18, 4, 8, 4, 16),
            (29, 2, 9, 3, 20),
            (79, 102, 80, 80, 67, 80),
        ),
        (
            "dog_coat_brushes",
            (
                "Replace a brush after the allowed number of appointments.",
                "Assign a brush per groomer with a spare for each long-coat specialist.",
            ),
            (
                lambda bookings, lifetime, staff, specialists: (
                    (bookings + lifetime - 1) // lifetime
                ),
                lambda bookings, lifetime, staff, specialists: staff + specialists,
            ),
            (141, 18, 9, 3),
            (217, 15, 10, 2),
            (193, 24, 8, 5),
            (8, 12, 15, 12, 9, 13),
        ),
        (
            "dog_bath_capacity",
            (
                "Allow cleaning after each bath except the last one per tub.",
                "Limit bookings by groomer availability using the time for a full visit.",
            ),
            (
                lambda minutes, tubs, bath, clean, staff: (
                    tubs * ((minutes + clean) // (bath + clean))
                ),
                lambda minutes, tubs, bath, clean, staff: staff * (minutes // bath),
            ),
            (185, 4, 23, 11, 3),
            (271, 5, 32, 15, 4),
            (313, 7, 45, 9, 4),
            (20, 24, 30, 32, 35, 24),
        ),
        # Candle making
        (
            "wick_reel_cm",
            (
                "Cut each wick to the container depth plus a trimming allowance.",
                "Take standard lengths from the reel, discarding its damaged end.",
            ),
            (
                lambda count, depth, trim, std, discard: count * (depth + trim),
                lambda count, depth, trim, std, discard: count * std + discard,
            ),
            (37, 16, 5, 20, 37),
            (41, 11, 6, 18, 15),
            (13, 24, 7, 27, 21),
            (777, 777, 697, 753, 403, 372),
        ),
        (
            "wax_pour_count",
            (
                "Set aside test wax and count complete pours of the chosen mass.",
                "Fill all the cavities of each available mold.",
            ),
            (
                lambda stock, test, grams, molds, cavities: (stock - test) // grams,
                lambda stock, test, grams, molds, cavities: molds * cavities,
            ),
            (2390, 112, 51, 7, 5),
            (4700, 91, 83, 5, 11),
            (1630, 86, 43, 6, 7),
            (44, 35, 55, 55, 35, 42),
        ),
        (
            "candle_cooling_minutes",
            (
                "Let the last poured tray cool while the earlier trays finish.",
                "Cool trays in separate cycles of the available cooling cabinet.",
            ),
            (
                lambda trays, pour, rest, capacity, cycle: trays * pour + rest,
                lambda trays, pour, rest, capacity, cycle: (
                    ((trays + capacity - 1) // capacity) * cycle
                ),
            ),
            (17, 8, 63, 7, 52),
            (19, 5, 70, 6, 53),
            (27, 4, 41, 5, 41),
            (199, 156, 165, 212, 149, 246),
        ),
        (
            "candle_label_stock",
            (
                "Print front and back labels with a spare pair for each box.",
                "Print one wrap label per candle plus spares and replacements for rejects.",
            ),
            (
                lambda boxes, items, extra, rejects: boxes * (items + 1) * 2,
                lambda boxes, items, extra, rejects: boxes * items + extra + rejects,
            ),
            (16, 11, 28, 7),
            (33, 5, 41, 22),
            (9, 18, 54, 19),
            (384, 211, 396, 228, 342, 235),
        ),
        # Watch repair
        (
            "watch_drift_seconds",
            (
                "Accumulate a constant daily error for a watch under test.",
                "Include the initial setting error and a slower daily drift.",
            ),
            (
                lambda days, fast, initial, slow: days * fast,
                lambda days, fast, initial, slow: initial + days * slow,
            ),
            (23, 7, 69, 4),
            (11, 9, 61, 5),
            (17, 5, 44, 3),
            (161, 161, 99, 116, 85, 95),
        ),
        (
            "bracelet_adjustment_mm",
            (
                "Fit full links and space out the clasp by the chosen amount.",
                "Fit short links and use a longer clasp.",
            ),
            (
                lambda count, full, clasp, short, other: count * full + clasp,
                lambda count, full, clasp, short, other: count * short + other,
            ),
            (13, 11, 14, 10, 31),
            (17, 8, 11, 7, 28),
            (21, 7, 8, 6, 33),
            (157, 161, 147, 147, 155, 159),
        ),
        (
            "watch_oil_doses",
            (
                "Count complete doses after losing some oil on the applicator.",
                "Count only the doses already sealed in unopened trays.",
            ),
            (
                lambda total, loss, dose, trays, units: (total - loss) // dose,
                lambda total, loss, dose, trays, units: trays * units,
            ),
            (361, 19, 6, 4, 13),
            (229, 23, 5, 8, 6),
            (584, 53, 9, 7, 8),
            (57, 52, 41, 48, 59, 56),
        ),
        (
            "watch_gear_revolutions",
            (
                "Count full turns when a pinion directly drives a larger gear.",
                "Count full turns on a separate reduction shaft.",
            ),
            (
                lambda turns, pinion, teeth, reduction: turns * pinion // teeth,
                lambda turns, pinion, teeth, reduction: turns // reduction,
            ),
            (481, 12, 77, 5),
            (693, 11, 96, 6),
            (587, 17, 65, 7),
            (74, 96, 79, 115, 153, 83),
        ),
        # Soap carving
        (
            "soap_shavings_grams",
            (
                "Measure the removed mass from each shaped bar.",
                "Weigh the shavings bin and subtract the empty bin mass.",
            ),
            (
                lambda bars, start, end, bin_mass, tare: bars * (start - end),
                lambda bars, start, end, bin_mass, tare: bin_mass - tare,
            ),
            (8, 136, 89, 493, 117),
            (12, 125, 76, 540, 85),
            (11, 117, 87, 516, 99),
            (376, 376, 588, 455, 330, 417),
        ),
        (
            "soap_relief_area",
            (
                "Leave a rectangular relief panel inside a uniform uncarved rim.",
                "Leave a plain section at one end across the whole block width.",
            ),
            (
                lambda w, h, rim, plain: (w - 2 * rim) * (h - 2 * rim),
                lambda w, h, rim, plain: w * (h - plain),
            ),
            (85, 47, 5, 17),
            (72, 54, 3, 10),
            (93, 61, 5, 8),
            (2775, 2550, 3168, 3168, 4233, 4929),
        ),
        (
            "soap_blade_passes",
            (
                "Cut repeated shallow layers to reach a requested depth.",
                "Rough out part of the depth and cut the rest in finishing passes.",
            ),
            (
                lambda depth, layer, rough, finish: (depth + layer - 1) // layer,
                lambda depth, layer, rough, finish: (
                    1 + (depth - rough + finish - 1) // finish
                ),
            ),
            (27, 5, 9, 2),
            (39, 3, 14, 4),
            (31, 2, 17, 3),
            (6, 10, 13, 8, 16, 6),
        ),
        (
            "soap_exhibit_positions",
            (
                "Fit blocks into equal rows on each shelf of a display.",
                "Use individual stands with a few positions reserved for signs.",
            ),
            (
                lambda shelves, width, block, stands, signs: shelves * (width // block),
                lambda shelves, width, block, stands, signs: stands - signs,
            ),
            (5, 134, 14, 47, 6),
            (9, 123, 24, 31, 4),
            (4, 212, 25, 28, 8),
            (45, 41, 45, 27, 32, 20),
        ),
    )
