"""English evaluation notices with two independent operational conditions."""

# x controls the delivery date and y controls a separate business process.
# Each pair of phrases describes continuity followed by a change of assignment.
_ROWS = (
    (
        "If the {x} {keep}, leave the delivery date promised at purchase on the invoice. Otherwise enter the current standard delivery date. If the {y} is still the one on the purchase order, send the invoice to the local print queue. Otherwise use the central queue.",
        "matches the purchase order",
        "differs from the purchase order",
    ),
    (
        "A change of {y} calls for a new packing slip. Keep the existing slip in all other cases. Use the current standard delivery date when the {x} {reset} and honor the original delivery promise otherwise.",
        "has stayed the same",
        "has changed",
    ),
    (
        "The delivery date agreed with the customer at checkout stands unless the {x} {reset}. In that event use the current standard delivery date. The returns address on the label stays as printed if the {y} matches the checkout record. If not, print the regional returns address.",
        "is the one recorded at checkout",
        "is no longer the one recorded at checkout",
    ),
    (
        "Where the {y} has been replaced, a supervisor must sign the release form. Elsewhere a clerk may sign. Record the delivery date first promised if the {x} {keep}. For all remaining orders record the current standard delivery date.",
        "has been retained",
        "has been replaced",
    ),
    (
        "Quote our current standard delivery date on the replacement order, with one exception. When the {x} {keep}, quote the delivery date we originally promised. A switch of {y} requires a new tracking alias. Without a switch, reuse the old alias.",
        "is the same as on the original order",
        "is different from the one on the original order",
    ),
    (
        "Route the claim to the original desk if the {y} is unchanged and to the regional desk otherwise. The desk must use the current standard delivery date if the {x} {reset}. In every other case it must uphold the delivery date promised at sale.",
        "is unchanged since the sale",
        "has changed since the sale",
    ),
    (
        "On reissue, copy the original promised delivery date except where the {x} {reset}. Use the current standard delivery date for those exceptions. If the {y} has changed, reissue the barcode. Otherwise copy the old barcode.",
        "still matches the dispatch record",
        "no longer matches the dispatch record",
    ),
    (
        "When the {y} remains as booked, the local office keeps the signed receipt. In other cases the head office keeps it. When the {x} {keep}, the customer keeps the delivery date promised at booking. In other cases the current standard delivery date applies.",
        "remains as booked",
        "differs from the booking",
    ),
    (
        "Set the date field to the current standard delivery date for orders whose {x} {reset}. All other orders get the date first promised for delivery. Set the audit field to manual review for orders whose {y} differs from the initial assignment. All others get automatic review.",
        "matches the initial assignment",
        "differs from the initial assignment",
    ),
    (
        "Use the account stamp for a {y} that is still the one on file. Use the branch stamp otherwise. Use the original promised delivery date for a {x} that {keep}. The current standard delivery date applies to the rest.",
        "is still the one listed at order entry",
        "is no longer the one listed at order entry",
    ),
    (
        "The current standard delivery date applies unless the {x} {keep}, in which case the date promised on the original receipt takes priority. If the {y} has changed, email a copy of the receipt to accounts. If it has not, file the copy locally.",
        "matches the original receipt",
        "has changed since the receipt was issued",
    ),
    (
        "The original document owner keeps editing rights while the {y} stays the same. A replacement transfers those rights to operations. Keep the original delivery promise unless the {x} {reset}. In that case overwrite it with the current standard delivery date.",
        "stays the same",
        "changes",
    ),
    (
        "If the {x} {reset}, our current standard delivery date supersedes the date promised at checkout. Otherwise that promise remains in force. If the {y} is still the one selected at checkout, our account code supersedes the branch code on the remittance slip. Otherwise the branch code remains in force.",
        "is still the one selected at checkout",
        "is different from the one selected at checkout",
    ),
    (
        "Print the batch number in blue when the {y} has changed and in black when it has not. Print the date promised for delivery at the time of purchase when the {x} {keep} and the current standard delivery date in all other cases.",
        "has not changed since purchase",
        "has changed since purchase",
    ),
    (
        "For a shipment whose {x} {keep}, confirm the date originally promised for delivery. For any other shipment confirm the current standard delivery date. For a shipment whose {y} matches the booking, confirm the weight in the local register. Otherwise confirm it in the central register.",
        "matches the booking",
        "does not match the booking",
    ),
    (
        "Assign a new carton reference if the {y} has changed since the order was placed. Otherwise retain the original reference. Assign the current standard delivery date if the {x} {reset}. Otherwise retain the delivery date promised when the order was placed.",
        "has remained the same since the order was placed",
        "has changed since the order was placed",
    ),
    (
        "Carry the delivery date promised on the initial quote into the final contract if the {x} {keep}. Otherwise insert the current standard delivery date. If the {y} differs from the quote, the contracts team files the signed copy. If it matches, the sales team files it.",
        "agrees with the initial quote",
        "differs from the initial quote",
    ),
    (
        "A match between the assigned {y} and the order record lets staff reuse the seal number. A mismatch requires a fresh number. On the delivery calendar a {x} that {reset} calls for the current standard delivery date. The date originally promised applies otherwise.",
        "matches the order record",
        "does not match the order record",
    ),
    (
        "Default to the delivery date we promised at reservation. Replace it with the current standard delivery date when the {x} {reset}. Default to a digital waybill. Replace it with a paper copy when the {y} is different from the one reserved.",
        "is the same as at reservation",
        "is different from the one reserved",
    ),
    (
        "For an unchanged {y}, keep the original billing contact. In the event of a change use the duty manager. For delivery, keep the date first promised whenever the {x} {keep}. In every other case use the current standard delivery date.",
        "has not been replaced",
        "has been replaced",
    ),
    (
        "An order qualifies for its originally promised delivery date if and only if the {x} {keep}. All other orders follow the current standard delivery date. An order qualifies for a local inventory check if and only if the {y} remains unchanged. All other checks go to the central team.",
        "remains unchanged",
        "has changed",
    ),
    (
        "If the {y} is no longer the one named on the order, send the stock report to the transfer desk. Otherwise send it to the original team. If the {x} {reset}, send the customer our current standard delivery date. Otherwise confirm the delivery date promised on the order.",
        "is still the one named on the order",
        "is no longer the one named on the order",
    ),
    (
        "Honor the delivery date promised on the first confirmation, except when the {x} {reset}. Then apply the current standard delivery date. Attach the branch copy of the customs form if the {y} matches that first confirmation. Attach the central copy otherwise.",
        "matches that first confirmation",
        "does not match that first confirmation",
    ),
    (
        "If a different {y} has taken over, have the receiving clerk scan the return label. Otherwise the dispatch clerk scans it. If the {x} {keep}, keep the delivery date promised to the buyer at checkout. Otherwise the current standard delivery date governs.",
        "has stayed in place since checkout",
        "has been replaced since checkout",
    ),
    (
        "Enter the current standard delivery date whenever the {x} {reset}. Enter the date initially promised for delivery in all other cases. Enter the original cost code whenever the {y} still matches the booking sheet. Enter the transfer cost code in all other cases.",
        "still matches the booking sheet",
        "no longer matches the booking sheet",
    ),
    (
        "Keep the existing notification list unless the {y} has changed. In that case use the regional list. Use the current standard delivery date unless the {x} {keep}. In that case keep the date first promised for delivery.",
        "has stayed as originally assigned",
        "has changed from the original assignment",
    ),
    (
        "Where the {x} {keep}, the original promised delivery date takes precedence. Elsewhere the current standard delivery date applies. Where the {y} is unchanged, the original insurance certificate takes precedence. Elsewhere the replacement certificate applies.",
        "is unchanged",
        "has changed",
    ),
    (
        "Show a transfer flag on the manifest if the {y} differs from the one on the dispatch note. Otherwise leave the flag blank. Show the current standard delivery date on the manifest if the {x} {reset}. Otherwise show the date initially promised to the customer.",
        "is the one on the dispatch note",
        "differs from the one on the dispatch note",
    ),
    (
        "Apply the current standard delivery date to any booking for which the {x} {reset}. Fulfil the original delivery promise for every other booking. Apply the new ledger prefix to any booking for which the {y} has been replaced. Retain the original prefix for every other booking.",
        "has not been replaced",
        "has been replaced",
    ),
    (
        "Choose the original proof of purchase when the {y} still matches the sales record and a certified copy otherwise. Choose the delivery date promised at sale when the {x} {keep} and the current standard delivery date otherwise.",
        "still matches the sales record",
        "no longer matches the sales record",
    ),
    (
        "Start the customer reply with the current standard delivery date. Substitute the date originally promised for delivery if the {x} {keep}. Start the internal log with the original routing code. Substitute the transfer code if the {y} has changed since booking.",
        "has not changed since booking",
        "has changed since booking",
    ),
    (
        "Stamp the export form at the local desk when the {y} matches the original instructions. Otherwise stamp it at headquarters. The delivery date first promised applies by default. When the {x} {reset}, replace it with the current standard delivery date.",
        "matches the original instructions",
        "differs from the original instructions",
    ),
)


def _family(template, same, changed):
    return tuple(
        template.format(x=x, y=y, keep=keep, reset=reset)
        for x, y in (("carrier", "warehouse"), ("warehouse", "carrier"))
        for keep, reset in ((same, changed), (changed, same))
    )


ENGLISH = tuple(_family(*row) for row in _ROWS)
