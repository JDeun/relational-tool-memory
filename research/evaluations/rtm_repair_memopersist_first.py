"""Paired arithmetic tools for eight fields, from papermaking to beekeeping."""


def pairs():
    """Return each tool pair with H, P, Q and the two outputs for each input."""
    return (
        # Papermaking
        (
            "paper_press_minutes",
            (
                "Time a pile of sheets by charging a whole press cycle per batch.",
                "Time the same pile on a press that handles one sheet at a time.",
            ),
            (
                lambda sheets, capacity, cycle, single: (
                    ((sheets + capacity - 1) // capacity) * cycle
                ),
                lambda sheets, capacity, cycle, single: sheets * single,
            ),
            (25, 6, 10, 2),
            (50, 4, 21, 5),
            (26, 6, 16, 2),
            (50, 50, 273, 250, 80, 52),
        ),
        (
            "sizing_grams",
            (
                "Add a starter dose to the sizing amount per kilo of pulp.",
                "Use the mill's per-kilo sizing rate, subject to a minimum dose.",
            ),
            (
                lambda kilos, recipe, starter, mill, minimum: kilos * recipe + starter,
                lambda kilos, recipe, starter, mill, minimum: max(
                    kilos * mill, minimum
                ),
            ),
            (6, 11, 9, 10, 83),
            (8, 5, 16, 7, 49),
            (18, 6, 40, 12, 57),
            (75, 83, 56, 56, 148, 216),
        ),
        (
            "trimmed_paper_area",
            (
                "Find the area left after trimming an equal border on all four sides.",
                "Find the area left after removing a binding strip along the top.",
            ),
            (
                lambda width, height, border, strip: (
                    (width - 2 * border) * (height - 2 * border)
                ),
                lambda width, height, border, strip: width * (height - strip),
            ),
            (64, 28, 4, 5),
            (36, 44, 2, 6),
            (56, 48, 2, 14),
            (1120, 1472, 1280, 1368, 2288, 1904),
        ),
        (
            "deckle_wire_cost",
            (
                "Price wire cut to length with one cutting fee.",
                "Price enough whole coils to cover the requested wire length.",
            ),
            (
                lambda length, rate, cutting, coil, price: length * rate + cutting,
                lambda length, rate, cutting, coil, price: (
                    ((length + coil - 1) // coil) * price
                ),
            ),
            (60, 4, 43, 23, 47),
            (80, 6, 40, 19, 136),
            (113, 5, 18, 13, 95),
            (283, 141, 520, 680, 583, 855),
        ),
        # Stargazing workshops
        (
            "eyepiece_minutes",
            (
                "Split the remaining session into whole turns after a group briefing.",
                "Divide the session evenly and deduct coaching time from each turn.",
            ),
            (
                lambda minutes, observers, briefing, coaching: (
                    (minutes - briefing) // observers
                ),
                lambda minutes, observers, briefing, coaching: (
                    minutes // observers - coaching
                ),
            ),
            (113, 7, 22, 3),
            (84, 6, 18, 5),
            (98, 11, 12, 2),
            (13, 13, 11, 9, 7, 6),
        ),
        (
            "stargazing_capacity",
            (
                "Limit admissions by the number of viewers the telescopes can serve.",
                "Limit admissions by how many people the guides can supervise.",
            ),
            (
                lambda bookings, scopes, viewers, guides, group: min(
                    bookings, scopes * viewers
                ),
                lambda bookings, scopes, viewers, guides, group: min(
                    bookings, guides * group
                ),
            ),
            (60, 8, 8, 6, 7),
            (31, 5, 7, 3, 11),
            (41, 8, 4, 4, 6),
            (60, 42, 31, 31, 32, 24),
        ),
        (
            "star_chart_copies",
            (
                "Print a chart per guest and a spare for each full or partial group.",
                "Print one chart per guest plus a percentage of extras rounded up.",
            ),
            (
                lambda guests, group, percent: guests + (guests + group - 1) // group,
                lambda guests, group, percent: guests + (guests * percent + 99) // 100,
            ),
            (94, 12, 7),
            (57, 10, 21),
            (110, 3, 11),
            (102, 101, 63, 69, 147, 123),
        ),
        (
            "sky_capture_seconds",
            (
                "Time a run of photographs including the pauses between exposures.",
                "Time a sequence of fixed observation windows.",
            ),
            (
                lambda frames, exposure, pause, windows, duration: (
                    frames * exposure + (frames - 1) * pause
                ),
                lambda frames, exposure, pause, windows, duration: windows * duration,
            ),
            (38, 8, 3, 3, 82),
            (26, 26, 3, 6, 102),
            (19, 7, 5, 5, 45),
            (415, 246, 751, 612, 223, 225),
        ),
        # Seed libraries
        (
            "seed_packet_count",
            (
                "Set aside reserve seeds before filling standard packets.",
                "Use the whole stock to fill packets enlarged by a bonus allotment.",
            ),
            (
                lambda stock, reserve, size, bonus: (stock - reserve) // size,
                lambda stock, reserve, size, bonus: stock // (size + bonus),
            ),
            (600, 100, 25, 5),
            (868, 87, 46, 3),
            (808, 183, 20, 5),
            (20, 20, 16, 17, 31, 32),
        ),
        (
            "packet_allowance",
            (
                "Add a reward per full lending circle to the member allowances.",
                "Give every member the base allowance and a flat bonus.",
            ),
            (
                lambda members, base, circle, reward, bonus: (
                    members * base + (members // circle) * reward
                ),
                lambda members, base, circle, reward, bonus: members * (base + bonus),
            ),
            (14, 6, 4, 11, 3),
            (35, 4, 7, 14, 2),
            (73, 8, 4, 17, 2),
            (117, 126, 210, 210, 890, 730),
        ),
        (
            "sprout_estimate",
            (
                "Round down each lot's expected sprouts using its germination rate.",
                "Apply the library's standard germination rate to the pooled seeds.",
            ),
            (
                lambda early, late, early_rate, late_rate, standard: (
                    early * early_rate // 100 + late * late_rate // 100
                ),
                lambda early, late, early_rate, late_rate, standard: (
                    (early + late) * standard // 100
                ),
            ),
            (134, 603, 75, 94, 65),
            (511, 256, 61, 68, 87),
            (343, 647, 80, 53, 86),
            (666, 479, 485, 667, 616, 851),
        ),
        (
            "seed_drawer_fit",
            (
                "Count envelopes in a grid with the long side across the drawer.",
                "Count envelopes in a grid with the long side running front to back.",
            ),
            (
                lambda width, depth, long_side, short_side: (
                    (width // long_side) * (depth // short_side)
                ),
                lambda width, depth, long_side, short_side: (
                    (width // short_side) * (depth // long_side)
                ),
            ),
            (78, 45, 14, 8),
            (49, 59, 18, 9),
            (86, 63, 11, 9),
            (25, 27, 12, 15, 49, 45),
        ),
        # Aquariums
        (
            "water_change_litres",
            (
                "Round a percentage of total tank volume down to whole litres.",
                "Replace a fixed number of litres per tank.",
            ),
            (
                lambda tanks, litres, percent, fixed: tanks * litres * percent // 100,
                lambda tanks, litres, percent, fixed: tanks * fixed,
            ),
            (6, 180, 15, 27),
            (5, 157, 26, 32),
            (17, 75, 21, 21),
            (162, 162, 204, 160, 267, 357),
        ),
        (
            "aquarium_refill_minutes",
            (
                "Round up the fill time using the main hose alone.",
                "Add priming time to the rounded-up fill time with both hoses.",
            ),
            (
                lambda litres, main, second, prime: (litres + main - 1) // main,
                lambda litres, main, second, prime: (
                    prime + (litres + main + second - 1) // (main + second)
                ),
            ),
            (286, 16, 8, 13),
            (162, 12, 6, 5),
            (108, 12, 7, 10),
            (18, 25, 14, 14, 9, 16),
        ),
        (
            "reef_light_watt_hours",
            (
                "Calculate daily energy for identical lamps on a timer.",
                "Count whole watt-hours for equal phases at full and half panel power.",
            ),
            (
                lambda lamps, watts, hours, panel, phase: lamps * watts * hours,
                lambda lamps, watts, hours, panel, phase: panel * phase * 3 // 2,
            ),
            (6, 9, 7, 86, 5),
            (2, 18, 6, 95, 3),
            (6, 34, 7, 82, 6),
            (378, 645, 216, 427, 1428, 738),
        ),
        (
            "gravel_volume",
            (
                "Find the volume of a uniform substrate bed across the entire tank.",
                "Measure a raised substrate bed that leaves a bare front channel.",
            ),
            (
                lambda length, width, shallow, channel, raised: (
                    length * width * shallow
                ),
                lambda length, width, shallow, channel, raised: (
                    length * (width - channel) * raised
                ),
            ),
            (85, 38, 7, 17, 8),
            (131, 36, 5, 15, 9),
            (111, 40, 4, 22, 12),
            (22610, 14280, 23580, 24759, 17760, 23976),
        ),
        # Camping
        (
            "campsite_fee",
            (
                "Price a campsite by camper and night with one group permit fee.",
                "Price a private pitch at a flat nightly rate.",
            ),
            (
                lambda campers, nights, individual, permit, pitch: (
                    campers * nights * individual + permit
                ),
                lambda campers, nights, individual, permit, pitch: nights * pitch,
            ),
            (5, 3, 8, 24, 48),
            (5, 5, 11, 23, 83),
            (4, 2, 13, 38, 47),
            (144, 144, 298, 415, 142, 94),
        ),
        (
            "trail_water_ml",
            (
                "Prorate water by walk time, rounding down to whole millilitres.",
                "Budget one full bottle at the start and another at each refill stop.",
            ),
            (
                lambda minutes, hourly, stops, bottle: minutes * hourly // 60,
                lambda minutes, hourly, stops, bottle: (stops + 1) * bottle,
            ),
            (247, 520, 5, 630),
            (225, 640, 3, 600),
            (110, 440, 1, 810),
            (2140, 3780, 2400, 2400, 806, 1620),
        ),
        (
            "campfire_logs",
            (
                "Reduce the trip's usual log budget for each mild night.",
                "Pack a full bundle per night plus an emergency bundle.",
            ),
            (
                lambda nights, usual, mild, saving, bundle: (
                    nights * usual - mild * saving
                ),
                lambda nights, usual, mild, saving, bundle: (nights + 1) * bundle,
            ),
            (5, 17, 2, 6, 13),
            (5, 11, 4, 2, 10),
            (4, 15, 1, 7, 7),
            (73, 78, 47, 60, 53, 35),
        ),
        (
            "tent_floor_space",
            (
                "Subtract a full-width gear bay from the tent floor.",
                "Subtract a square storage corner from the tent floor.",
            ),
            (
                lambda length, width, bay, corner: (length - bay) * width,
                lambda length, width, bay, corner: length * width - corner**2,
            ),
            (244, 190, 36, 66),
            (268, 200, 29, 71),
            (291, 137, 60, 98),
            (39520, 42004, 47800, 48559, 31647, 30263),
        ),
        # Restoration
        (
            "frame_gilding_length",
            (
                "Add a fixed length of gilding to each corner of the frame.",
                "Add a percentage to the frame perimeter and round up.",
            ),
            (
                lambda width, height, corner, percent: (
                    2 * (width + height) + 4 * corner
                ),
                lambda width, height, corner, percent: (
                    (2 * (width + height) * (100 + percent) + 99) // 100
                ),
            ),
            (42, 78, 6, 10),
            (23, 129, 5, 7),
            (76, 84, 3, 10),
            (264, 264, 324, 326, 332, 352),
        ),
        (
            "mosaic_replacement_count",
            (
                "Count tiles in damaged rows or columns, counting intersections once.",
                "Count all tiles except those in the intact central patch.",
            ),
            (
                lambda rows, columns, bad_rows, bad_columns, intact: (
                    bad_rows * columns + (rows - bad_rows) * bad_columns
                ),
                lambda rows, columns, bad_rows, bad_columns, intact: (
                    rows * columns - intact
                ),
            ),
            (17, 16, 3, 7, 205),
            (14, 21, 3, 5, 176),
            (16, 24, 6, 4, 253),
            (146, 67, 118, 118, 184, 131),
        ),
        (
            "archive_cleaning_minutes",
            (
                "Time cleaning by page plus one drying period after each batch.",
                "Time cleaning page by page using a slower dry method.",
            ),
            (
                lambda pages, wet_time, batch, drying, dry_time: (
                    pages * wet_time + ((pages + batch - 1) // batch) * drying
                ),
                lambda pages, wet_time, batch, drying, dry_time: pages * dry_time,
            ),
            (84, 4, 5, 11, 6),
            (103, 3, 4, 8, 7),
            (92, 2, 5, 16, 6),
            (523, 504, 517, 721, 488, 552),
        ),
        (
            "veneer_patch_area",
            (
                "Measure a square patch with a narrow surround added on all sides.",
                "Measure two rectangular strips cut to reinforce the same panel.",
            ),
            (
                lambda side, margin, length, width: (side + 2 * margin) ** 2,
                lambda side, margin, length, width: 2 * length * width,
            ),
            (35, 5, 56, 20),
            (18, 3, 23, 11),
            (32, 3, 52, 20),
            (2025, 2240, 576, 506, 1444, 2080),
        ),
        # Dance rehearsals
        (
            "dance_run_counts",
            (
                "Count all beats in dance phrases and a final pose.",
                "Count beats in complete musical bars.",
            ),
            (
                lambda phrases, beats, pose, bars, meter: phrases * beats + pose,
                lambda phrases, beats, pose, bars, meter: bars * meter,
            ),
            (7, 8, 4, 15, 4),
            (11, 8, 5, 23, 4),
            (10, 8, 5, 10, 4),
            (60, 60, 93, 92, 85, 40),
        ),
        (
            "rehearsal_pairs",
            (
                "Count every possible pair once per rehearsal session.",
                "Count pairs in fixed rounds per session, resting any unpaired dancer.",
            ),
            (
                lambda dancers, rounds, sessions: (
                    (dancers * (dancers - 1) // 2) * sessions
                ),
                lambda dancers, rounds, sessions: (dancers // 2) * rounds * sessions,
            ),
            (11, 17, 6),
            (11, 11, 3),
            (10, 12, 5),
            (330, 510, 165, 165, 225, 300),
        ),
        (
            "stage_line_width",
            (
                "Find the width of one line of evenly spaced dancers.",
                "Split an even cast into two compact lines and add a central gap.",
            ),
            (
                lambda dancers, spacing, compact, gap: (dancers - 1) * spacing,
                lambda dancers, spacing, compact, gap: (dancers - 2) * compact + gap,
            ),
            (18, 97, 51, 221),
            (20, 85, 70, 245),
            (12, 112, 52, 167),
            (1649, 1037, 1615, 1505, 1232, 687),
        ),
        (
            "studio_charge",
            (
                "Pay for each started half hour at the standard rehearsal rate.",
                "Use a block booking with a base fee and per-minute overtime.",
            ),
            (
                lambda minutes, half_hour, included, base, overtime: (
                    ((minutes + 29) // 30) * half_hour
                ),
                lambda minutes, half_hour, included, base, overtime: (
                    base + max(0, minutes - included) * overtime
                ),
            ),
            (123, 34, 106, 136, 1),
            (159, 58, 111, 93, 3),
            (64, 59, 76, 105, 1),
            (170, 153, 348, 237, 177, 105),
        ),
        # Beekeeping
        (
            "honey_jar_yield",
            (
                "Fill jars from the combined honey harvest after one filtering loss.",
                "Fill jars separately from each hive's unfiltered harvest.",
            ),
            (
                lambda hives, grams, loss, jar: (hives * grams - loss) // jar,
                lambda hives, grams, loss, jar: hives * (grams // jar),
            ),
            (5, 2150, 640, 400),
            (8, 3625, 269, 525),
            (3, 5063, 1195, 200),
            (25, 25, 54, 48, 69, 75),
        ),
        (
            "hive_inspection_minutes",
            (
                "Allow extra time for flagged hives during a solo inspection.",
                "Time two teams sharing hives evenly, with a checklist per hive.",
            ),
            (
                lambda colonies, routine, flagged, extra, checklist: (
                    colonies * routine + flagged * extra
                ),
                lambda colonies, routine, flagged, extra, checklist: (
                    ((colonies + 1) // 2) * checklist
                ),
            ),
            (30, 8, 1, 5, 14),
            (13, 6, 4, 12, 18),
            (25, 10, 3, 15, 12),
            (245, 210, 126, 126, 295, 156),
        ),
        (
            "wax_block_count",
            (
                "Reserve one share of the wax for repairs and cast large blocks.",
                "Set aside a fixed mass and cast full blocks in a smaller mold.",
            ),
            (
                lambda wax, shares, large, reserve, small: (
                    (wax - wax // shares) // large
                ),
                lambda wax, shares, large, reserve, small: (wax - reserve) // small,
            ),
            (3336, 9, 238, 1478, 191),
            (4384, 7, 262, 1347, 149),
            (2697, 5, 267, 856, 134),
            (12, 9, 14, 20, 8, 13),
        ),
        (
            "apiary_fence_posts",
            (
                "Count fence posts on all four sides with shared corner posts.",
                "Count posts for an open straight barrier including both endpoints.",
            ),
            (
                lambda length, width, spacing, barrier: (
                    2
                    * (
                        (length + spacing - 1) // spacing
                        + (width + spacing - 1) // spacing
                    )
                ),
                lambda length, width, spacing, barrier: (
                    1 + (barrier + spacing - 1) // spacing
                ),
            ),
            (32, 23, 2, 116),
            (38, 10, 4, 72),
            (16, 21, 6, 89),
            (56, 59, 26, 19, 14, 16),
        ),
    )
