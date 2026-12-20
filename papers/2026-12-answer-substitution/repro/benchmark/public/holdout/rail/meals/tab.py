ALLOCATION = {"bowl": 1, "platter": 0}

def envelope(writer, recovery, lane, event):
    source = "group" if lane == "archive" else "attempt"
    slip = [event[source]] * 2
    seat = ALLOCATION[writer]
    if lane == "mirror" or (lane == "queue" and recovery == "oven"):
        seat = 1 - seat
    slip[seat] = event["unit"]
    return slip
