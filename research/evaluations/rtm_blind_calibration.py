"""Calibration only. Each pair describes the origin and destination of one record."""

PAIRS = (
    (
        "the freight broker submitting pickup requests",
        "the dispatch office that accepts incoming pickup requests",
    ),
    (
        "the courier app that transmits delivery signatures",
        "the billing platform importing those delivery signatures",
    ),
    (
        "the shipping clerk forwarding container manifests",
        "the port terminal where incoming manifests are read",
    ),
    (
        "the fleet tracker broadcasting truck positions",
        "the map service collecting truck position reports",
    ),
    (
        "the dairy supplier issuing daily price lists",
        "the grocery chain downloading those price lists",
    ),
    (
        "the produce scale that relays bag weights",
        "the checkout terminal reading weights from the scale",
    ),
    (
        "the supermarket placing weekly bread orders",
        "the bakery desk taking orders from supermarkets",
    ),
    (
        "the bicycle rental desk uploading return records",
        "the booking portal collecting bicycle return records",
    ),
    (
        "the ski shop sending rental reservations",
        "the resort system that imports rental reservations",
    ),
    (
        "the tool hire counter filing damage reports",
        "the claims office reviewing incoming damage reports",
    ),
    (
        "the appliance store exporting warranty registrations",
        "the manufacturer accepting registrations from retailers",
    ),
    (
        "the cash register that posts refund details",
        "the accounting service pulling refund details from registers",
    ),
    (
        "the clothing retailer publishing clearance prices",
        "the shopping app fetching published clearance prices",
    ),
    (
        "the loading dock scanner streaming pallet identifiers",
        "the stockroom database ingesting scanned pallet identifiers",
    ),
    (
        "the warehouse that sends replenishment orders",
        "the wholesaler taking replenishment orders from warehouses",
    ),
    (
        "the packing station releasing carton weight reports",
        "the freight calculator loading reports from packing stations",
    ),
)
