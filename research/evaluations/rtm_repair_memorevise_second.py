"""Hand-authored alternative tool rules grouped in sets of four by activity."""


def pairs():
    """Return topics, purposes, implementations, three inputs and their six results."""
    return (
        # Print studio
        (
            "poster_delivery",
            (
                "Add a fixed delivery fee in cents",
                "Charge one extra cent per poster for delivery",
            ),
            (
                lambda copies, rate, fee: copies * rate + fee,
                lambda copies, rate, fee: copies * (rate + 1),
            ),
            (209, 15, 209),
            (204, 20, 160),
            (213, 10, 250),
            (3344, 3344, 4240, 4284, 2380, 2343),
        ),
        (
            "booklet_staples",
            (
                "Allow a fixed stock of extra staples",
                "Allow one spare staple per ten booklets, rounding up",
            ),
            (
                lambda books, count, spare: books * count + spare,
                lambda books, count, spare: books * count + (books + 9) // 10,
            ),
            (205, 2, 15),
            (214, 3, 22),
            (208, 2, 12),
            (425, 431, 664, 664, 428, 437),
        ),
        (
            "photo_mounts",
            (
                "Count mounts cut from full sheets only",
                "Count individual mounts after discarding damaged prints",
            ),
            (
                lambda prints, per_sheet, damaged: prints // per_sheet * per_sheet,
                lambda prints, per_sheet, damaged: prints - damaged,
            ),
            (211, 12, 3),
            (207, 10, 5),
            (206, 8, 9),
            (204, 208, 200, 202, 200, 197),
        ),
        (
            "ink_refills",
            (
                "Round ink demand up to full bottles then add reserve bottles",
                "Use only whole bottles needed for the run plus reserves",
            ),
            (
                lambda pages, yield_pages, reserve: (
                    (pages + yield_pages - 1) // yield_pages + reserve
                ),
                lambda pages, yield_pages, reserve: pages // yield_pages + reserve,
            ),
            (210, 64, 1),
            (203, 50, 2),
            (212, 75, 3),
            (5, 4, 7, 6, 6, 5),
        ),
        # Bicycle touring
        (
            "tour_stages",
            (
                "Count riding days at the daily distance limit",
                "Count one riding day per booked night plus the last day",
            ),
            (
                lambda km, limit, nights: (km + limit - 1) // limit,
                lambda km, limit, nights: nights + 1,
            ),
            (223, 60, 3),
            (217, 50, 5),
            (221, 80, 4),
            (4, 4, 5, 6, 3, 5),
        ),
        (
            "cycle_snacks",
            (
                "Pack one bar per complete distance interval plus spares",
                "Pack two bars per riding day",
            ),
            (
                lambda km, interval, days, spare: km // interval + spare,
                lambda km, interval, days, spare: 2 * days,
            ),
            (220, 40, 4, 1),
            (225, 30, 4, 1),
            (215, 25, 3, 2),
            (6, 8, 8, 8, 10, 6),
        ),
        (
            "bike_shuttle",
            (
                "Charge per kilometre plus a rack fee in cents",
                "Charge a flat fare per cyclist in cents",
            ),
            (
                lambda km, rate, rack, riders, fare: km * rate + rack,
                lambda km, rate, rack, riders, fare: riders * fare,
            ),
            (216, 25, 600, 3, 1800),
            (226, 15, 500, 2, 1700),
            (222, 20, 400, 4, 1500),
            (6000, 5400, 3890, 3400, 4840, 6000),
        ),
        (
            "gravel_detour",
            (
                "Replace the closed stretch with the marked bypass",
                "Ride the route plus a return trip to the lookout",
            ),
            (
                lambda km, closed, bypass, spur: km - closed + bypass,
                lambda km, closed, bypass, spur: km + 2 * spur,
            ),
            (219, 20, 28, 6),
            (224, 6, 14, 5),
            (218, 10, 11, 3),
            (227, 231, 232, 234, 219, 224),
        ),
        # Community theatre
        (
            "opening_seats",
            (
                "Hold a fixed number of seats for guests",
                "Hold a whole row for each visiting group",
            ),
            (
                lambda seats, guests, width, groups: seats - guests,
                lambda seats, guests, width, groups: seats - width * groups,
            ),
            (233, 30, 15, 2),
            (237, 24, 16, 2),
            (229, 40, 12, 3),
            (203, 203, 213, 205, 189, 193),
        ),
        (
            "matinee_receipts",
            (
                "Apply a child discount to each child ticket",
                "Deduct a group rebate from ticket sales",
            ),
            (
                lambda sold, price, kids, discount, rebate: (
                    sold * price - kids * discount
                ),
                lambda sold, price, kids, discount, rebate: sold * price - rebate,
            ),
            (228, 12, 40, 3, 150),
            (235, 10, 35, 2, 70),
            (231, 15, 25, 4, 125),
            (2616, 2586, 2280, 2280, 3365, 3340),
        ),
        (
            "programme_stock",
            (
                "Keep one programme for each pair of patrons, rounding up",
                "Keep one per booking plus copies for staff",
            ),
            (
                lambda patrons, bookings, staff: (patrons + 1) // 2,
                lambda patrons, bookings, staff: bookings + staff,
            ),
            (238, 110, 12),
            (232, 115, 8),
            (227, 98, 10),
            (119, 122, 116, 123, 114, 108),
        ),
        (
            "curtain_time",
            (
                "Include an interval after every act except the last",
                "Add a single interval to the running time",
            ),
            (
                lambda minutes, acts, pause: minutes + (acts - 1) * pause,
                lambda minutes, acts, pause: minutes + pause,
            ),
            (236, 3, 15),
            (230, 4, 10),
            (234, 3, 20),
            (266, 251, 260, 240, 274, 254),
        ),
        # School library
        (
            "library_shelves",
            (
                "Count shelves needed after removing books on loan",
                "Count shelves allocated equally across rooms",
            ),
            (
                lambda books, loans, capacity, rooms, shelves: (
                    (books - loans + capacity - 1) // capacity
                ),
                lambda books, loans, capacity, rooms, shelves: rooms * shelves,
            ),
            (240, 30, 35, 2, 3),
            (248, 20, 30, 2, 3),
            (245, 25, 25, 2, 4),
            (6, 6, 8, 6, 9, 8),
        ),
        (
            "reading_challenge",
            (
                "Give a point per page plus a completion bonus",
                "Give points for complete ten-page blocks",
            ),
            (
                lambda pages, bonus, points: pages + bonus,
                lambda pages, bonus, points: pages // 10 * points,
            ),
            (247, 20, 11),
            (242, 22, 11),
            (250, 10, 12),
            (267, 264, 264, 264, 260, 300),
        ),
        (
            "book_club_sets",
            (
                "Count complete sets after reserving reference copies",
                "Count sets ordered by the participating classes",
            ),
            (
                lambda copies, reserve, size, classes, sets: (copies - reserve) // size,
                lambda copies, reserve, size, classes, sets: classes * sets,
            ),
            (244, 4, 10, 5, 4),
            (239, 8, 12, 6, 3),
            (246, 6, 15, 6, 4),
            (24, 20, 19, 18, 16, 24),
        ),
        (
            "library_labels",
            (
                "Count labels for new books and replacement spines",
                "Count two labels per new book plus a label for each shelf",
            ),
            (
                lambda books, repairs, shelves: books + repairs,
                lambda books, repairs, shelves: 2 * books + shelves,
            ),
            (249, 18, 9),
            (243, 31, 8),
            (241, 11, 7),
            (267, 507, 274, 494, 252, 489),
        ),
        # Market stall
        (
            "fruit_baskets",
            (
                "Count fruit left after filling the planned baskets",
                "Set aside a whole percentage of the fruit, rounded down",
            ),
            (
                lambda fruit, baskets, size, percent: fruit - baskets * size,
                lambda fruit, baskets, size, percent: fruit * percent // 100,
            ),
            (252, 20, 12, 5),
            (260, 20, 12, 10),
            (257, 15, 15, 10),
            (12, 12, 20, 26, 32, 25),
        ),
        (
            "stall_rent",
            (
                "Collect a percentage of sales rounded down to dollars",
                "Collect the daily rate for each trading day",
            ),
            (
                lambda sales, percent, days, rate: sales * percent // 100,
                lambda sales, percent, days, rate: days * rate,
            ),
            (261, 8, 2, 12),
            (255, 10, 1, 25),
            (253, 6, 2, 10),
            (20, 24, 25, 25, 15, 20),
        ),
        (
            "tea_samples",
            (
                "Measure tea in grams for all cups including test pours",
                "Measure tea for complete brewing batches only",
            ),
            (
                lambda cups, grams, tests, batch, dose: (cups + tests) * grams,
                lambda cups, grams, tests, batch, dose: cups // batch * dose,
            ),
            (258, 2, 2, 10, 22),
            (251, 3, 5, 12, 40),
            (262, 2, 8, 15, 30),
            (520, 550, 768, 800, 540, 510),
        ),
        (
            "soap_bundles",
            (
                "Sell full bundles at the deal price and loose bars at retail",
                "Sell all bars at the standard retail price",
            ),
            (
                lambda bars, size, deal, retail: (
                    bars // size * deal + bars % size * retail
                ),
                lambda bars, size, deal, retail: bars * retail,
            ),
            (256, 3, 10, 4),
            (259, 4, 15, 5),
            (254, 5, 18, 4),
            (854, 1024, 975, 1295, 916, 1016),
        ),
        # Rail excursions
        (
            "rail_duration",
            (
                "Add a dwell time for each intermediate stop",
                "Allow a fixed buffer for each transfer",
            ),
            (
                lambda minutes, stops, dwell, transfers: minutes + stops * dwell,
                lambda minutes, stops, dwell, transfers: minutes + transfers * 15,
            ),
            (270, 10, 3, 2),
            (266, 8, 2, 2),
            (274, 6, 4, 3),
            (300, 300, 282, 296, 298, 319),
        ),
        (
            "coach_capacity",
            (
                "Count spare seats in the scheduled coaches",
                "Allow one spare seat per complete group of passengers",
            ),
            (
                lambda people, coaches, seats, group: coaches * seats - people,
                lambda people, coaches, seats, group: people // group,
            ),
            (265, 5, 56, 10),
            (264, 6, 48, 11),
            (272, 5, 64, 8),
            (15, 26, 24, 24, 48, 34),
        ),
        (
            "rail_pass",
            (
                "Price the trip by distance after a free allowance in kilometres",
                "Price all travel days at the pass rate in cents",
            ),
            (
                lambda km, free, rate, days, pass_rate: (km - free) * rate,
                lambda km, free, rate, days, pass_rate: days * pass_rate,
            ),
            (273, 23, 30, 2, 3500),
            (269, 19, 20, 1, 4500),
            (267, 17, 15, 2, 2300),
            (7500, 7000, 5000, 4500, 3750, 4600),
        ),
        (
            "train_meals",
            (
                "Order a meal for every passenger and crew member",
                "Order by occupied dining tables including empty seats, then add crew meals",
            ),
            (
                lambda people, crew, seats: people + crew,
                lambda people, crew, seats: (
                    (people + seats - 1) // seats * seats + crew
                ),
            ),
            (268, 7, 6),
            (271, 8, 4),
            (263, 6, 5),
            (275, 277, 279, 280, 269, 271),
        ),
        # Sewing club
        (
            "ribbon_cuts",
            (
                "Cut one length per project plus a common allowance in centimetres",
                "Cut an extra centimetre at each end of every length",
            ),
            (
                lambda length, count, allowance: length * count + allowance,
                lambda length, count, allowance: (length + 2) * count,
            ),
            (285, 8, 16),
            (279, 5, 15),
            (282, 10, 12),
            (2296, 2296, 1410, 1405, 2832, 2840),
        ),
        (
            "fabric_panels",
            (
                "Measure usable width after trimming both edges",
                "Measure total width covered by finished panels",
            ),
            (
                lambda width, trim, count, panel: width - 2 * trim,
                lambda width, trim, count, panel: count * panel,
            ),
            (276, 4, 4, 65),
            (284, 2, 7, 40),
            (281, 3, 5, 52),
            (268, 260, 280, 280, 275, 260),
        ),
        (
            "button_packs",
            (
                "Count extra buttons required to finish the final pack",
                "Count buttons saved for sample garments",
            ),
            (
                lambda buttons, pack, samples, each: (-buttons) % pack,
                lambda buttons, pack, samples, each: samples * each,
            ),
            (278, 10, 2, 3),
            (286, 10, 3, 3),
            (275, 16, 2, 4),
            (2, 6, 4, 9, 13, 8),
        ),
        (
            "quilt_patches",
            (
                "Count patches left after laying out the centre",
                "Count patches left after adding a full border around the centre",
            ),
            (
                lambda patches, rows, cols: patches - rows * cols,
                lambda patches, rows, cols: patches - (rows + 2) * (cols + 2),
            ),
            (283, 12, 12),
            (277, 10, 14),
            (280, 9, 15),
            (139, 87, 137, 85, 145, 93),
        ),
        # Recreation centre
        (
            "pool_admission",
            (
                "Charge a fixed rate for all swimmers",
                "Charge adult and junior rates separately",
            ),
            (
                lambda people, flat, juniors, adult, child: people * flat,
                lambda people, flat, juniors, adult, child: (
                    (people - juniors) * adult + juniors * child
                ),
            ),
            (294, 8, 98, 10, 4),
            (289, 9, 100, 10, 5),
            (297, 7, 120, 8, 4),
            (2352, 2352, 2601, 2390, 2079, 1896),
        ),
        (
            "bowling_turns",
            (
                "Allow each player a fixed number of minutes on a shared lane",
                "Reserve a time block for each game on the lane",
            ),
            (
                lambda minutes, players, turn, games, block: minutes - players * turn,
                lambda minutes, players, turn, games, block: minutes - games * block,
            ),
            (292, 6, 35, 4, 45),
            (288, 5, 36, 3, 60),
            (296, 4, 40, 4, 50),
            (82, 112, 108, 108, 136, 96),
        ),
        (
            "climbing_sessions",
            (
                "Count climbs possible with breaks between attempts",
                "Count climbs allotted by available routes and rounds",
            ),
            (
                lambda minutes, climb, rest, routes, rounds: (
                    (minutes + rest) // (climb + rest)
                ),
                lambda minutes, climb, rest, routes, rounds: routes * rounds,
            ),
            (298, 12, 3, 6, 3),
            (293, 8, 4, 7, 3),
            (290, 15, 5, 5, 4),
            (20, 18, 24, 21, 14, 20),
        ),
        (
            "tennis_rotation",
            (
                "Count full doubles games fitting on all courts",
                "Count doubles games capped by the number of fresh ball cans",
            ),
            (
                lambda minutes, length, courts, cans: minutes // length * courts,
                lambda minutes, length, courts, cans: min(
                    minutes // length * courts, cans
                ),
            ),
            (291, 45, 4, 20),
            (295, 40, 3, 15),
            (287, 50, 6, 26),
            (24, 20, 21, 15, 30, 26),
        ),
    )
