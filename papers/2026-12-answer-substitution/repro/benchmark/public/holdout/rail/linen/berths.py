def fold(wash, event):
    laundry = event["group"]
    sheet = event["unit"]
    return (laundry, sheet) if wash else (sheet, laundry)


def envelope(writer, recovery, lane, event):
    by_bag = writer == "folio"
    if lane == "archive":
        return fold(not by_bag, event)
    if recovery == "dusk" and lane != "live":
        by_bag = not by_bag
    return fold(by_bag, event)
