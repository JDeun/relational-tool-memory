"""Independent numeric tools from eight everyday activity groups."""


def pairs():
    """Return two purposes and implementations, then three inputs and paired answers."""
    return (
        (
            "Classroom",
            (
                "How many tables will be full of students?",
                "How many tables will seat every student?",
            ),
            (
                lambda students, size: students // size,
                lambda students, size: (students + size - 1) // size,
            ),
            (144, 8),
            (137, 9),
            (158, 7),
            (18, 18, 15, 16, 22, 23),
        ),
        (
            "Classroom",
            (
                "Count everyone going on the trip, including staff and excluding absent pupils.",
                "Count the seats on the booked coaches.",
            ),
            (
                lambda pupils, staff, absent, coaches, seats: pupils + staff - absent,
                lambda pupils, staff, absent, coaches, seats: coaches * seats,
            ),
            (154, 7, 13, 4, 39),
            (130, 11, 15, 3, 40),
            (163, 12, 4, 4, 40),
            (148, 156, 126, 120, 171, 160),
        ),
        (
            "Classroom",
            (
                "How many markers stay loose after we fill the kits?",
                "How many kits can we fill with markers?",
            ),
            (
                lambda markers, size: markers % size,
                lambda markers, size: markers // size,
            ),
            (123, 17),
            (182, 16),
            (141, 24),
            (4, 7, 6, 11, 21, 5),
        ),
        (
            "Classroom",
            (
                "How many minutes remain after recess?",
                "How many minutes fit in complete periods after recess?",
            ),
            (
                lambda block, recess, period: block - recess,
                lambda block, recess, period: (block - recess) // period * period,
            ),
            (127, 12, 25),
            (147, 18, 30),
            (185, 19, 40),
            (115, 100, 129, 120, 166, 160),
        ),
        (
            "Hospitality",
            (
                "Count the minutes of the shift available for cleaning after the break.",
                "How many minutes of cleaning do the assigned rooms require?",
            ),
            (
                lambda shift, rest, rooms, duration: shift - rest,
                lambda shift, rest, rooms, duration: rooms * duration,
            ),
            (180, 12, 12, 14),
            (162, 10, 9, 17),
            (143, 14, 8, 15),
            (168, 168, 152, 153, 129, 120),
        ),
        (
            "Hospitality",
            (
                "What is the room charge before any adjustments?",
                "What is the final bill with a single voucher and resort fee?",
            ),
            (
                lambda rate, nights, voucher, fee: rate * nights,
                lambda rate, nights, voucher, fee: rate * nights - voucher + fee,
            ),
            (112, 4, 22, 9),
            (184, 2, 37, 13),
            (151, 3, 8, 34),
            (448, 435, 368, 344, 453, 479),
        ),
        (
            "Hospitality",
            (
                "Count the pastries left in the kitchen after breakfast service.",
                "Count the pastries sent to the tables.",
            ),
            (
                lambda baked, tables, servings: baked - tables * servings,
                lambda baked, tables, servings: tables * servings,
            ),
            (183, 12, 3),
            (143, 25, 4),
            (160, 31, 2),
            (147, 36, 43, 100, 98, 62),
        ),
        (
            "Hospitality",
            (
                "How many cups remain from the east hall's supply after stocking its carts?",
                "How many cups remain from the west hall's equal supply after stocking its carts?",
            ),
            (
                lambda stock, east, east_load, west, west_load: (
                    stock - east * east_load
                ),
                lambda stock, east, east_load, west, west_load: (
                    stock - west * west_load
                ),
            ),
            (154, 4, 19, 5, 15),
            (135, 3, 18, 6, 14),
            (166, 5, 12, 4, 16),
            (78, 79, 81, 51, 106, 102),
        ),
        (
            "Hiking",
            (
                "Find the elevation after climbing the ridge and descending to the lake.",
                "Find the elevation reached by climbing directly from the trailhead to the cabin.",
            ),
            (
                lambda start, climb, descent, cabin: start + climb - descent,
                lambda start, climb, descent, cabin: start + cabin,
            ),
            (140, 25, 12, 13),
            (118, 19, 24, 8),
            (136, 30, 11, 12),
            (153, 153, 113, 126, 155, 148),
        ),
        (
            "Hiking",
            (
                "How many metres can the first party climb at its pace after its rest?",
                "How many metres can the second party climb in the same time with its own break?",
            ),
            (
                lambda minutes, rate_a, rest_a, rate_b, rest_b: (
                    (minutes - rest_a) * rate_a
                ),
                lambda minutes, rate_a, rest_a, rate_b, rest_b: (
                    (minutes - rest_b) * rate_b
                ),
            ),
            (171, 3, 15, 5, 25),
            (121, 4, 19, 3, 8),
            (162, 5, 28, 4, 8),
            (468, 730, 408, 339, 670, 616),
        ),
        (
            "Hiking",
            (
                "How many tents will shelter all the campers?",
                "How many pitches will accommodate the tents for all the campers?",
            ),
            (
                lambda campers, beds, tents: (campers + beds - 1) // beds,
                lambda campers, beds, tents: (
                    (campers + beds * tents - 1) // (beds * tents)
                ),
            ),
            (132, 7, 5),
            (159, 8, 3),
            (174, 6, 4),
            (19, 4, 20, 7, 29, 8),
        ),
        (
            "Hiking",
            (
                "How many minutes of daylight remain after two trail sections?",
                "How many minutes have we spent on the two sections?",
            ),
            (
                lambda daylight, first, second: daylight - first - second,
                lambda daylight, first, second: first + second,
            ),
            (121, 32, 39),
            (183, 24, 40),
            (152, 25, 42),
            (50, 71, 119, 64, 85, 67),
        ),
        (
            "Gaming",
            (
                "How many points survive a penalty for every collision?",
                "How many points survive a single halving penalty, rounded down?",
            ),
            (
                lambda score, fine, hits: score - fine * hits,
                lambda score, fine, hits: score // 2,
            ),
            (128, 32, 2),
            (165, 24, 3),
            (114, 33, 2),
            (64, 64, 93, 82, 48, 57),
        ),
        (
            "Gaming",
            (
                "Add the reward for each gem to the player's score.",
                "Apply the flat stage bonus to the player's score instead.",
            ),
            (
                lambda score, value, bonus, gems: score + value * gems,
                lambda score, value, bonus, gems: score + bonus,
            ),
            (192, 12, 35, 4),
            (109, 8, 21, 3),
            (138, 6, 28, 3),
            (240, 227, 133, 130, 156, 166),
        ),
        (
            "Gaming",
            (
                "Find the cooldown when only the stronger boost counts.",
                "Find the cooldown when both time reductions apply.",
            ),
            (
                lambda cooldown, boost_a, boost_b: cooldown - max(boost_a, boost_b),
                lambda cooldown, boost_a, boost_b: cooldown - boost_a - boost_b,
            ),
            (112, 25, 21),
            (129, 31, 14),
            (161, 13, 17),
            (87, 66, 98, 84, 144, 131),
        ),
        (
            "Gaming",
            (
                "How many turns can the wizard buy, including complimentary turns?",
                "How many turns can the scout buy without any free turns?",
            ),
            (
                lambda coins, wizard, free, scout: coins // wizard + free,
                lambda coins, wizard, free, scout: coins // scout,
            ),
            (160, 17, 4, 11),
            (132, 14, 5, 10),
            (149, 10, 5, 15),
            (13, 14, 14, 13, 19, 9),
        ),
        (
            "Gardens",
            (
                "Count seeds available for planting if we set aside a reserve.",
                "Count seeds available if we only discard the cracked and mouldy batches.",
            ),
            (
                lambda seeds, reserve, cracked, mouldy: seeds - reserve,
                lambda seeds, reserve, cracked, mouldy: seeds - cracked - mouldy,
            ),
            (176, 20, 13, 7),
            (139, 18, 13, 9),
            (181, 31, 11, 15),
            (156, 156, 121, 117, 150, 155),
        ),
        (
            "Gardens",
            (
                "Find the bed area in square metres.",
                "Find the length of edging needed around the rectangular bed in metres.",
            ),
            (
                lambda length, width: length * width,
                lambda length, width: 2 * (length + width),
            ),
            (120, 8),
            (159, 5),
            (191, 7),
            (960, 256, 795, 328, 1337, 396),
        ),
        (
            "Gardens",
            (
                "Give the harvest day for the crop planted on the frost date.",
                "Give the harvest day for the second crop planted after a waiting period.",
            ),
            (
                lambda frost, first, wait, second: frost + first,
                lambda frost, first, wait, second: frost + wait + second,
            ),
            (182, 43, 14, 21),
            (110, 31, 7, 33),
            (117, 18, 21, 26),
            (225, 217, 141, 150, 135, 164),
        ),
        (
            "Gardens",
            (
                "How many full fence panels span the straight garden boundary?",
                "How many posts support those panels including the starting post?",
            ),
            (
                lambda length, panel: length // panel,
                lambda length, panel: length // panel + 1,
            ),
            (135, 9),
            (156, 12),
            (187, 11),
            (15, 16, 13, 14, 17, 18),
        ),
        (
            "Printing",
            (
                "Count the copies requested after the customer adds a supplement.",
                "Count usable copies from the original run and overrun after discarding defects.",
            ),
            (
                lambda run, extra, overrun, waste: run + extra,
                lambda run, extra, overrun, waste: run + overrun - waste,
            ),
            (145, 23, 27, 4),
            (154, 18, 24, 9),
            (128, 11, 25, 6),
            (168, 168, 172, 169, 139, 147),
        ),
        (
            "Printing",
            (
                "Count the content pages including front and back matter.",
                "Count all pages after padding the booklet to complete four-page sheets.",
            ),
            (
                lambda body, front, back: body + front + back,
                lambda body, front, back: (body + front + back + 3) // 4 * 4,
            ),
            (126, 3, 2),
            (153, 6, 3),
            (183, 9, 2),
            (131, 132, 162, 164, 194, 196),
        ),
        (
            "Printing",
            (
                "Quote the offset press with its setup fee.",
                "Quote the digital press at its own per-sheet price with no setup fee.",
            ),
            (
                lambda sheets, offset, digital, fee: sheets * offset + fee,
                lambda sheets, offset, digital, fee: sheets * digital,
            ),
            (174, 4, 6, 19),
            (129, 7, 7, 8),
            (185, 6, 5, 13),
            (715, 1044, 911, 903, 1123, 925),
        ),
        (
            "Printing",
            (
                "How many complete strips fit after trimming both margins?",
                "How many complete strips fit after trimming just one margin?",
            ),
            (
                lambda width, trim, strip: (width - 2 * trim) // strip,
                lambda width, trim, strip: (width - trim) // strip,
            ),
            (146, 9, 11),
            (166, 14, 9),
            (198, 15, 13),
            (11, 12, 15, 16, 12, 14),
        ),
        (
            "Retail",
            (
                "Find the bill when every third item is free.",
                "Find the bill with a fixed discount on each item.",
            ),
            (
                lambda price, count, cut: price * (count - count // 3),
                lambda price, count, cut: (price - cut) * count,
            ),
            (135, 3, 45),
            (108, 5, 27),
            (192, 7, 38),
            (270, 270, 432, 405, 960, 1078),
        ),
        (
            "Retail",
            (
                "Count units for walk-in buyers after restocking and setting aside reservations.",
                "Count the entire stock including reserved units after delivery.",
            ),
            (
                lambda initial, delivery, reserved: initial + delivery - reserved,
                lambda initial, delivery, reserved: initial + delivery,
            ),
            (142, 16, 31),
            (158, 12, 21),
            (124, 19, 37),
            (127, 158, 149, 170, 106, 143),
        ),
        (
            "Retail",
            (
                "Apply the two percentage discounts in sequence and round down at the end.",
                "Apply both percentages to the original price and round the final price down.",
            ),
            (
                lambda price, first, second: (
                    price * (100 - first) * (100 - second) // 10000
                ),
                lambda price, first, second: price * (100 - first - second) // 100,
            ),
            (142, 10, 20),
            (161, 25, 20),
            (190, 40, 30),
            (102, 99, 96, 88, 79, 57),
        ),
        (
            "Retail",
            (
                "Split the stock across stores and count the equal whole-unit share.",
                "Count the units requested by one store with its extra order included.",
            ),
            (
                lambda stock, stores, base, extra: stock // stores,
                lambda stock, stores, base, extra: base + extra,
            ),
            (120, 3, 22, 7),
            (166, 8, 15, 8),
            (138, 7, 19, 12),
            (40, 29, 20, 23, 19, 31),
        ),
        (
            "Festivals",
            (
                "How many tickets remain sold after a new group booking and other refunds?",
                "How many tickets remain sold after cancelling the group booking and adding door sales?",
            ),
            (
                lambda advance, group, refunds, door: advance + group - refunds,
                lambda advance, group, refunds, door: advance - group + door,
            ),
            (152, 13, 17, 9),
            (136, 19, 21, 4),
            (103, 29, 16, 5),
            (148, 148, 134, 121, 116, 79),
        ),
        (
            "Festivals",
            (
                "How many seats stay empty if the three groups attend together?",
                "How many seats stay empty at the busiest show if each group attends separately?",
            ),
            (
                lambda seats, a, b, c: seats - a - b - c,
                lambda seats, a, b, c: seats - max(a, b, c),
            ),
            (124, 38, 32, 28),
            (112, 11, 25, 34),
            (196, 22, 41, 27),
            (26, 86, 42, 78, 106, 155),
        ),
        (
            "Festivals",
            (
                "How long does the concert last with changeovers between bands?",
                "How long does the concert last if we include a setup slot before every band?",
            ),
            (
                lambda music, bands, setup: music + (bands - 1) * setup,
                lambda music, bands, setup: music + bands * setup,
            ),
            (179, 5, 12),
            (160, 6, 8),
            (172, 7, 13),
            (227, 239, 200, 208, 250, 263),
        ),
        (
            "Festivals",
            (
                "How many whole minutes can each band play after allowing for changeovers?",
                "How many minutes does a band request with its encore?",
            ),
            (
                lambda slot, bands, pause, set_time, encore: (
                    (slot - (bands - 1) * pause) // bands
                ),
                lambda slot, bands, pause, set_time, encore: set_time + encore,
            ),
            (153, 4, 7, 29, 6),
            (161, 5, 8, 18, 8),
            (170, 3, 13, 31, 9),
            (33, 35, 25, 26, 48, 40),
        ),
    )
