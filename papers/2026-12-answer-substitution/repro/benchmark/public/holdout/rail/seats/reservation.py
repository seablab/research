def stub_stock(place, lane):
    if lane in {"queue", "escrow"}:
        return place["attempt"]
    return place["group"]


def envelope(writer, recovery, lane, event):
    ticket = event["unit"]
    stub = stub_stock(event, lane)
    coupons = [ticket, stub]
    if writer == "pocket":
        coupons.reverse()
    if recovery == "foil" and lane in ("queue", "escrow"):
        return coupons.pop(), coupons.pop()
    return tuple(coupons)
