"""Discrete operational arithmetic for eight fresh fields of the gate holdout."""

FIELDS = (
    "cable cars",
    "airport baggage",
    "climbing walls",
    "elevators",
    "ferry tickets",
    "toll plazas",
    "parking garages",
    "ice rinks",
)


def pairs():
    """Return paired rules, two record inputs, a query and six fixed outputs."""
    return (
        # Cable cars
        (
            "gondola_boardings",
            (
                "Include the departure at opening and then dispatch at regular intervals.",
                "Wait for an initial briefing, then use the shortened departure interval.",
            ),
            (
                lambda window, interval, brief, short: 1 + window // interval,
                lambda window, interval, brief, short: 1 + (window - brief) // short,
            ),
            (163, 19, 34, 16),
            (197, 23, 24, 16),
            (251, 21, 46, 17),
            (9, 9, 9, 11, 12, 13),
        ),
        (
            "cable_car_ticket_bundle",
            (
                "Sell a group pass if it costs less than individual tickets.",
                "Apply a reduced rate to riders beyond the group threshold.",
            ),
            (
                lambda riders, fare, bundle, threshold, reduced: min(
                    riders * fare, bundle
                ),
                lambda riders, fare, bundle, threshold, reduced: (
                    min(riders, threshold) * fare + max(0, riders - threshold) * reduced
                ),
            ),
            (34, 13, 271, 15, 8),
            (7, 29, 296, 12, 17),
            (26, 21, 310, 14, 13),
            (271, 347, 203, 203, 310, 450),
        ),
        (
            "cable_car_cabin_places",
            (
                "Keep a block of places free in every cabin.",
                "Close a set of cabins and fill the rest.",
            ),
            (
                lambda cabins, seats, block, closed: cabins * (seats - block),
                lambda cabins, seats, block, closed: (cabins - closed) * seats,
            ),
            (13, 16, 2, 3),
            (17, 12, 4, 2),
            (24, 14, 1, 4),
            (182, 160, 136, 180, 312, 280),
        ),
        (
            "gondola_exit_delay",
            (
                "Take the express unloading path for small groups and queue for larger ones.",
                "Release passengers at fixed intervals, up to the group limit at each release.",
            ),
            (
                lambda passengers, limit, express, extra, hold: (
                    express
                    if passengers <= limit
                    else express + (passengers - limit) * extra
                ),
                lambda passengers, limit, express, extra, hold: (
                    hold * ((passengers + limit - 1) // limit)
                ),
            ),
            (23, 26, 9, 4, 38),
            (31, 27, 8, 6, 18),
            (57, 41, 7, 5, 35),
            (9, 38, 32, 36, 87, 70),
        ),
        # Airport baggage
        (
            "bag_belt_travel_seconds",
            (
                "Take the forward arc along a circular belt to the pickup point.",
                "Take a shortcut across the terminal at a slower belt speed.",
            ),
            (
                lambda origin, pickup, loop, cut, pace: (pickup - origin) % loop,
                lambda origin, pickup, loop, cut, pace: cut * pace,
            ),
            (71, 28, 143, 25, 4),
            (121, 77, 211, 31, 3),
            (21, 59, 132, 17, 6),
            (100, 100, 167, 93, 38, 102),
        ),
        (
            "baggage_overweight_charge",
            (
                "Bill every excess kilo up to a maximum charge.",
                "Bill each started block of five excess kilos at the block price.",
            ),
            (
                lambda mass, free, rate, cap, block: min(
                    cap, max(0, mass - free) * rate
                ),
                lambda mass, free, rate, cap, block: (
                    ((max(0, mass - free) + 4) // 5) * block
                ),
            ),
            (39, 21, 8, 171, 29),
            (36, 16, 7, 210, 35),
            (51, 27, 6, 91, 31),
            (144, 116, 140, 140, 91, 155),
        ),
        (
            "carousel_bag_spacing",
            (
                "Count complete bag positions after excluding the maintenance gap.",
                "Limit bags to the number of painted markers per belt section.",
            ),
            (
                lambda loop, gap, pitch, sections, markers: (loop - gap) // pitch,
                lambda loop, gap, pitch, sections, markers: sections * markers,
            ),
            (411, 24, 9, 8, 6),
            (583, 31, 8, 9, 7),
            (336, 59, 6, 12, 3),
            (43, 48, 69, 63, 46, 36),
        ),
        (
            "bag_cart_turns",
            (
                "Send oversize bags and regular bags on separate cart trips.",
                "Mix all bags on a smaller cart and fill it before each trip.",
            ),
            (
                lambda regular, large, capacity, small: (
                    (regular + capacity - 1) // capacity
                    + (large + capacity - 1) // capacity
                ),
                lambda regular, large, capacity, small: (
                    (regular + large + small - 1) // small
                ),
            ),
            (21, 17, 20, 19),
            (35, 23, 17, 16),
            (43, 9, 14, 13),
            (3, 2, 5, 4, 5, 4),
        ),
        # Climbing walls
        (
            "climbing_wall_lanes",
            (
                "Reserve one lane per instructor and use the rest for visitors.",
                "Partition the whole wall into wider self-guided lanes.",
            ),
            (
                lambda width, lane, staff, wide: width // lane - staff,
                lambda width, lane, staff, wide: width // wide,
            ),
            (349, 29, 3, 36),
            (519, 26, 2, 37),
            (463, 21, 4, 29),
            (9, 9, 17, 14, 18, 15),
        ),
        (
            "boulder_rounds",
            (
                "Allow another attempt whenever the rest timer resets, including time zero.",
                "Allow one attempt at the end of each completed round.",
            ),
            (
                lambda duration, rest, attempt, round_time: (
                    1 + duration // (rest + attempt)
                ),
                lambda duration, rest, attempt, round_time: duration // round_time,
            ),
            (139, 12, 5, 11),
            (147, 8, 7, 14),
            (103, 14, 6, 13),
            (9, 12, 10, 10, 6, 7),
        ),
        (
            "route_tag_inventory",
            (
                "Mark each route at its start and at regular intervals up to the top.",
                "Issue one pack of tags per route with extra shared spares.",
            ),
            (
                lambda height, step, routes, pack, extra: routes * (1 + height // step),
                lambda height, step, routes, pack, extra: routes * pack + extra,
            ),
            (179, 17, 9, 9, 13),
            (213, 29, 11, 8, 21),
            (242, 23, 8, 8, 16),
            (99, 94, 88, 109, 88, 80),
        ),
        (
            "climb_session_entry",
            (
                "Stop admitting guests when all harnesses are checked out.",
                "Stop admitting guests when every route reaches its occupancy limit.",
            ),
            (
                lambda guests, stock, held, routes, limit: min(guests, stock - held),
                lambda guests, stock, held, routes, limit: min(guests, routes * limit),
            ),
            (71, 63, 11, 9, 5),
            (48, 51, 4, 10, 4),
            (57, 59, 13, 8, 7),
            (52, 45, 47, 40, 46, 56),
        ),
        # Elevators
        (
            "lift_travel_seconds",
            (
                "Use an express lift with a fixed wait before departure.",
                "Use a local lift that pauses at every intermediate floor.",
            ),
            (
                lambda start, end, step, wait, pause: abs(start - end) * step + wait,
                lambda start, end, step, wait, pause: (
                    abs(start - end) * step + (abs(start - end) - 1) * pause
                ),
            ),
            (3, 17, 4, 39, 3),
            (28, 13, 3, 37, 4),
            (11, 21, 5, 43, 3),
            (95, 95, 82, 101, 93, 77),
        ),
        (
            "elevator_dispatch_floor",
            (
                "Choose the nearest idle car and report its distance in floors.",
                "Call the car parked at the lobby if the request is below the switch floor, otherwise call the top car.",
            ),
            (
                lambda floor, idle1, idle2, switch, top: min(
                    abs(idle1 - floor), abs(idle2 - floor)
                ),
                lambda floor, idle1, idle2, switch, top: (
                    floor - 1 if floor < switch else top - floor
                ),
            ),
            (7, 18, 21, 14, 33),
            (23, 16, 9, 15, 30),
            (16, 19, 6, 18, 29),
            (11, 6, 7, 7, 3, 15),
        ),
        (
            "elevator_service_stops",
            (
                "Serve every multiple of the step size in the inclusive floor range.",
                "Serve a block of floors starting at the lower end, skipping a reserved section.",
            ),
            (
                lambda lo, hi, step, block, reserved: hi // step - (lo - 1) // step,
                lambda lo, hi, step, block, reserved: (
                    min(hi - lo + 1, block) - reserved
                ),
            ),
            (11, 49, 4, 21, 5),
            (9, 66, 3, 23, 9),
            (14, 52, 5, 12, 6),
            (10, 16, 20, 14, 8, 6),
        ),
        (
            "freight_lift_cycles",
            (
                "Use a lift reserved for pallets and allow partial loads.",
                "Move pallets in a shared lift that reserves some spaces for carts.",
            ),
            (
                lambda pallets, dedicated, shared, carts: (
                    (pallets + dedicated - 1) // dedicated
                ),
                lambda pallets, dedicated, shared, carts: (
                    (pallets + shared - carts - 1) // (shared - carts)
                ),
            ),
            (171, 17, 21, 9),
            (263, 19, 25, 13),
            (115, 13, 14, 5),
            (11, 15, 14, 22, 9, 13),
        ),
        # Ferry tickets
        (
            "ferry_family_pass",
            (
                "Cover a limited number of riders with one pass, then charge per rider.",
                "Apply the discounted passenger fare to all riders in the party.",
            ),
            (
                lambda party, covered, price, adult, discount: (
                    price + max(0, party - covered) * adult
                ),
                lambda party, covered, price, adult, discount: party * discount,
            ),
            (9, 6, 84, 14, 14),
            (8, 7, 75, 16, 14),
            (5, 6, 66, 18, 16),
            (126, 126, 91, 112, 66, 80),
        ),
        (
            "ferry_return_price",
            (
                "Add a peak surcharge to each crossing that starts before the cutoff.",
                "Sell a fixed return ticket at a premium over the two base fares.",
            ),
            (
                lambda outgoing, incoming, cutoff, fare, peak: (
                    2 * fare + peak * ((outgoing < cutoff) + (incoming < cutoff))
                ),
                lambda outgoing, incoming, cutoff, fare, peak: 2 * fare + peak,
            ),
            (7, 14, 16, 33, 8),
            (11, 15, 13, 36, 7),
            (9, 12, 14, 27, 5),
            (82, 74, 79, 79, 64, 59),
        ),
        (
            "ferry_bike_bundles",
            (
                "Buy one ticket per block of bikes, including the last partial block.",
                "Buy a group ticket and extra tickets for bikes beyond its allowance.",
            ),
            (
                lambda bikes, block, price, allowance, group: (
                    ((bikes + block - 1) // block) * price
                ),
                lambda bikes, block, price, allowance, group: (
                    group + max(0, bikes - allowance) * price
                ),
            ),
            (22, 5, 9, 19, 23),
            (17, 6, 13, 19, 26),
            (29, 4, 10, 23, 33),
            (45, 50, 39, 26, 80, 93),
        ),
        (
            "vehicle_deck_booking",
            (
                "Buy a deck allocation in whole metres with a minimum length.",
                "Pay for each vehicle separately at a fixed rate.",
            ),
            (
                lambda cars, length, minimum, rate, each: (
                    max(cars * length, minimum) * rate
                ),
                lambda cars, length, minimum, rate, each: cars * each,
            ),
            (14, 4, 39, 8, 37),
            (11, 5, 67, 6, 41),
            (7, 6, 53, 7, 42),
            (448, 518, 402, 451, 371, 294),
        ),
        # Toll plazas
        (
            "toll_axle_charge",
            (
                "Charge each axle beyond the base allowance.",
                "Bill a uniform rate for every axle.",
            ),
            (
                lambda axles, free, base, extra, flat: (
                    base + max(0, axles - free) * extra
                ),
                lambda axles, free, base, extra, flat: axles * flat,
            ),
            (8, 3, 43, 9, 11),
            (5, 2, 36, 15, 12),
            (6, 4, 22, 11, 9),
            (88, 88, 81, 60, 44, 54),
        ),
        (
            "toll_lane_capacity",
            (
                "Count complete vehicle service intervals within the open period.",
                "Reserve the first part of the period for a shift change and open an extra lane.",
            ),
            (
                lambda seconds, lanes, cycle, delay: lanes * (seconds // cycle),
                lambda seconds, lanes, cycle, delay: (
                    (lanes + 1) * ((seconds - delay) // cycle)
                ),
            ),
            (681, 4, 17, 61),
            (720, 5, 20, 120),
            (835, 6, 21, 163),
            (160, 180, 180, 180, 234, 224),
        ),
        (
            "toll_distance_units",
            (
                "Round the full trip up to the next toll zone.",
                "Subtract a free segment and bill each shorter zone entered.",
            ),
            (
                lambda start, end, zone, free, short: (end - start + zone - 1) // zone,
                lambda start, end, zone, free, short: (
                    (end - start - free + short - 1) // short
                ),
            ),
            (13, 83, 11, 24, 9),
            (24, 133, 17, 10, 12),
            (17, 149, 19, 13, 14),
            (7, 6, 7, 9, 7, 9),
        ),
        (
            "toll_queue_wait",
            (
                "Use a lane dedicated to the queued vehicles until the last clears.",
                "Split the queue between two booths after a startup delay.",
            ),
            (
                lambda queue, serve, delay, slow: queue * serve,
                lambda queue, serve, delay, slow: delay + ((queue + 1) // 2) * slow,
            ),
            (29, 9, 31, 13),
            (43, 7, 53, 10),
            (17, 14, 47, 18),
            (261, 226, 301, 273, 238, 209),
        ),
        # Parking garages
        (
            "garage_stay_charge",
            (
                "Pay for started hours up to a daily cap.",
                "Apply a flat fee plus one unit for each complete half hour.",
            ),
            (
                lambda minutes, rate, cap, flat, unit: min(
                    cap, ((minutes + 59) // 60) * rate
                ),
                lambda minutes, rate, cap, flat, unit: flat + (minutes // 30) * unit,
            ),
            (171, 13, 52, 14, 5),
            (242, 16, 72, 17, 6),
            (328, 18, 83, 29, 4),
            (39, 39, 72, 65, 83, 69),
        ),
        (
            "garage_entry_spaces",
            (
                "Reserve a fixed number of spaces on each deck.",
                "Close one deck and reserve accessible spaces only on the ground floor.",
            ),
            (
                lambda decks, places, per, ground: decks * (places - per),
                lambda decks, places, per, ground: (decks - 1) * places - ground,
            ),
            (7, 52, 7, 12),
            (8, 65, 10, 15),
            (4, 73, 14, 21),
            (315, 300, 440, 440, 236, 198),
        ),
        (
            "garage_ramp_distance",
            (
                "Drive up one ramp and through one aisle per level.",
                "Take the spiral ramp using a full turn every two levels.",
            ),
            (
                lambda floors, ramp, aisle, turn: floors * (ramp + aisle),
                lambda floors, ramp, aisle, turn: ((floors + 1) // 2) * turn,
            ),
            (7, 45, 17, 123),
            (6, 53, 26, 131),
            (9, 37, 24, 115),
            (434, 492, 474, 393, 549, 575),
        ),
        (
            "garage_gate_openings",
            (
                "Schedule the first gate at minute zero and then cycle the gate regularly.",
                "Open after each full cycle and add extra releases during rush hour.",
            ),
            (
                lambda minutes, period, other, extra: 1 + minutes // period,
                lambda minutes, period, other, extra: minutes // other + extra,
            ),
            (276, 15, 24, 5),
            (198, 11, 18, 6),
            (372, 21, 25, 7),
            (19, 16, 19, 17, 18, 21),
        ),
        # Ice rinks
        (
            "rink_resurfacing_passes",
            (
                "Divide rink width by effective coverage after overlap, rounding up.",
                "Use full-width passes and add a fixed number of finishing passes.",
            ),
            (
                lambda width, blade, overlap, extra: (
                    (width + blade - overlap - 1) // (blade - overlap)
                ),
                lambda width, blade, overlap, extra: (
                    (width + blade - 1) // blade + extra
                ),
            ),
            (231, 22, 4, 2),
            (276, 25, 3, 4),
            (283, 27, 8, 2),
            (13, 13, 13, 16, 15, 13),
        ),
        (
            "rink_practice_minutes",
            (
                "Distribute a session equally among squads after a single resurfacing.",
                "Deduct a fixed changeover allowance from every squad's slot.",
            ),
            (
                lambda session, squads, resurface, change: (
                    (session - resurface) // squads
                ),
                lambda session, squads, resurface, change: session // squads - change,
            ),
            (157, 4, 24, 4),
            (189, 5, 35, 7),
            (224, 6, 17, 5),
            (33, 35, 30, 30, 34, 32),
        ),
        (
            "rink_side_seats",
            (
                "Place seating along both long sides and exclude the team bench.",
                "Use all four sides and leave gaps at the four corners.",
            ),
            (
                lambda length, width, pitch, bench, gap: (2 * length - bench) // pitch,
                lambda length, width, pitch, bench, gap: (
                    (2 * (length + width) - 4 * gap) // pitch
                ),
            ),
            (181, 67, 5, 23, 41),
            (229, 83, 6, 35, 29),
            (167, 91, 4, 46, 24),
            (67, 66, 70, 84, 72, 105),
        ),
        (
            "ice_skate_pairs",
            (
                "Count complete left and right skate pairs from loose stock.",
                "Issue the boxed pairs after excluding boxes set aside for repairs.",
            ),
            (
                lambda left, right, boxes, repair: min(left, right),
                lambda left, right, boxes, repair: boxes - repair,
            ),
            (61, 38, 56, 14),
            (73, 57, 76, 11),
            (92, 113, 127, 23),
            (38, 42, 57, 65, 92, 104),
        ),
    )
